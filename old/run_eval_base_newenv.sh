#!/bin/bash
#SBATCH --job-name=eval-base-q35
#SBATCH --account=AIFAC_F02_1251
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=00:30:00
#SBATCH --output=/leonardo_work/AIFAC_F02_1251/anna/SDPO_acsl_rl/slurm_logs/%x-%j.out
# Base-model evaluation (same protocol as run_acsl.sh: n=16, temperature 0.6, top-p 0.95, no thinking) for models that
# need a newer vLLM than sdpo_verl_env has (Qwen3.5). Uses gen_env through scripts/eval_acsl_newenv.py.
# One model per GPU, in parallel, each with its own compile cache (a shared cache crashed job 66062527).
# Usage: sbatch run_eval_base_newenv.sh [model dirs...]   (default: Qwen3.5 2B, 4B, 9B)
set -euo pipefail
BASE=/leonardo_work/AIFAC_F02_1251/anna
cd "$BASE/SDPO_acsl_rl"
MODELS=("$@"); [ ${#MODELS[@]} -gt 0 ] || MODELS=("$BASE/models/Qwen3.5-2B" "$BASE/models/Qwen3.5-4B" "$BASE/models/Qwen3.5-9B")
SETS=${SETS:-"datasets/acsl_code datasets/mceval_c"}
EVAL_N=${EVAL_N:-16}
MAX_TOKENS=${MAX_TOKENS:-8192}                  # as in training (data.max_response_length)
TAG=${TAG:-}                                   # suffix for result files, e.g. _tok8192
TEMPERATURE=${TEMPERATURE:-0.6} TOP_P=${TOP_P:-0.95}   # eval_acsl.py defaults (the paper's validation settings)
export EVAL_SAMPLING_EXTRA=${EVAL_SAMPLING_EXTRA:-}   # JSON of further vLLM sampling parameters, see scripts/eval_acsl_newenv.py
RESULTS=output_logs/eval

source "$BASE/gen_env/bin/activate"
module load gcc/12.2.0   # the tests are compiled with gcc, as in run_acsl.sh
COMPAT_DIR=$(ls -d "$BASE"/cuda-compat/usr/local/cuda-*/compat 2>/dev/null | tail -1)
[ -n "$COMPAT_DIR" ] || { echo "No compat libraries under $BASE/cuda-compat"; exit 1; }
export LD_LIBRARY_PATH="$COMPAT_DIR:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$BASE/cache/hf"
export XDG_CACHE_HOME="$BASE/cache" OMP_NUM_THREADS=8 VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE="$BASE/cache"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
mkdir -p "$RESULTS"
echo "Node: $(hostname)  models: ${MODELS[*]}  sets: $SETS"

gpu=0
for MODEL in "${MODELS[@]}"; do
  (
    export CUDA_VISIBLE_DEVICES=$gpu
    export VLLM_CACHE_ROOT="$BASE/cache/vllm_eval_${SLURM_JOB_ID:-local}_$gpu"
    export TRITON_CACHE_DIR="$BASE/cache/triton_eval_${SLURM_JOB_ID:-local}_$gpu"
    for SET in $SETS; do
      OUT="$RESULTS/base_$(basename "$MODEL")_$(basename "$SET")_n$EVAL_N$TAG.json"
      [ -f "$OUT" ] && { echo "exists: $OUT"; continue; }
      python scripts/eval_acsl_newenv.py run --model "$MODEL" --data "$SET/test.parquet" --n "$EVAL_N" --out "$OUT" \
        --max-tokens "$MAX_TOKENS" --max-model-len $((MAX_TOKENS + 4096)) --temperature "$TEMPERATURE" --top-p "$TOP_P" \
        > "$RESULTS/$(basename "$OUT" .json).log" 2>&1 && echo "done: $OUT" || echo "FAILED: $OUT (see ${OUT%.json}.log)"
    done
    rm -rf "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"
  ) &
  gpu=$((gpu + 1))
done
wait

for SET in $SETS; do
  echo "=== $(basename "$SET")"
  python - "$RESULTS" "$(basename "$SET")" "$EVAL_N" "$TAG" <<'EOF'
import glob, json, sys
d, s, n, tag = sys.argv[1:]
keys = ["format_ok", "compiles", "all_tests", "reward_no_verify"]
print(f"{'model':40s}" + "".join(f"{k:>18s}" for k in keys))
for p in sorted(glob.glob(f"{d}/base_*_{s}_n{n}{tag}.json")):
    r = json.load(open(p))["summary"]
    print(f"{p.split('base_')[1].rsplit('_' + s, 1)[0]:40s}" + "".join(f"{r.get(f'{k}/mean@{n}', float('nan')):18.3f}" for k in keys))
EOF
done
