#!/bin/bash
#SBATCH --job-name=passrate-prove
#SBATCH --account=AIFAC_F02_1251
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=00:30:00
#SBATCH --output=/leonardo_work/AIFAC_F02_1251/anna/SDPO_acsl_rl/output_logs/passrate_prove/%x-%j.out
# Setting 2 (contract + code) pass rates on the code_v3 problems with the contract prompt (prove_libc), as the
# setting-1 check: train 8 tries at temperature 1.0, val + test 16 tries at 0.6 / top-p 0.95, no thinking.
# "solved" = all tests pass and Frama-C/WP proves the whole contract (training reward: postcondition rule, smoke tests).
# Usage: MODEL=.../Qwen3-4B sbatch run_passrate_prove.sh
set -euo pipefail
BASE=/leonardo_work/AIFAC_F02_1251/anna
MODEL=${MODEL:?MODEL}
DIR=output_logs/passrate_prove
NAME=$(basename "$MODEL")
cd "$BASE/SDPO_acsl_rl"
source "$BASE/sdpo_verl_env/bin/activate"
set +u; source "$BASE/env.sh"; set -u      # Frama-C, Alt-Ergo, Z3
module load gcc/12.2.0
export LD_LIBRARY_PATH="$(ls -d "$BASE"/cuda-compat/usr/local/cuda-*/compat | tail -1):${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$BASE/cache/hf" XDG_CACHE_HOME="$BASE/cache" PYTHONPATH="$PWD"
export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE="$BASE/cache" VLLM_WORKER_MULTIPROC_METHOD=spawn
export SLURM_CPUS_PER_TASK=32   # eval_acsl.py scores with half of them; two runs share the node
unset ROCR_VISIBLE_DEVICES
ulimit -c 0
run() {   # gpu split n temperature
  CUDA_VISIBLE_DEVICES=$1 VLLM_CACHE_ROOT="$BASE/cache/vllm_${SLURM_JOB_ID}_$2" \
    TRITON_CACHE_DIR="$BASE/cache/triton_${SLURM_JOB_ID}_$2" \
    python scripts/eval_acsl.py run --model "$MODEL" --data "$DIR/$2.parquet" --n "$3" --temperature "$4" \
    --top-p "$5" --out "$DIR/${NAME}_$2.json" > "$DIR/${NAME}_$2.log" 2>&1
}
run 0 train 8 1.0 1.0 &
run 1 valtest 16 0.6 0.95 &
wait
rm -rf "$BASE"/cache/vllm_${SLURM_JOB_ID}_* "$BASE"/cache/triton_${SLURM_JOB_ID}_*
for S in train valtest; do echo "== $NAME $S"; python -c "import json,sys; s=json.load(open(sys.argv[1]))['summary']; print({k: round(v, 3) for k, v in s.items()})" "$DIR/${NAME}_$S.json"; done
