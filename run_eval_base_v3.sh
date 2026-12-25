#!/bin/bash
#SBATCH --job-name=eval-base-v3
#SBATCH --account=AIFAC_F02_1251
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=01:30:00
#SBATCH --output=/leonardo_work/AIFAC_F02_1251/anna/SDPO_acsl_rl/slurm_logs/%x-%j.out
# Base-model evaluations for run_v3.sh, in the same environment and with the same settings and file names as its
# evaluation after training (so run_v3.sh can be run with BASE_EVAL=0). One evaluation set per GPU, in parallel.
# Usage: MODEL=.../Qwen3-4B SETS="datasets/code_v3_pilot4b datasets/mceval_c datasets/humaneval_c" sbatch run_eval_base_v3.sh
set -euo pipefail
BASE=/leonardo_work/AIFAC_F02_1251/anna
MODEL=${MODEL:?model}; SETS=${SETS:?sets}; EVAL_N=${EVAL_N:-16}
cd "$BASE/SDPO_acsl_rl"
source "$BASE/${VENV:-sdpo_verl_env35}/bin/activate"   # sdpo_verl_env35 for Qwen3.5 / Gemma 4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME="$BASE/cache/hf"
export XDG_CACHE_HOME="$BASE/cache" FLASHINFER_WORKSPACE_BASE="$BASE/cache" VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONUNBUFFERED=1 VLLM_USE_V1=1 PYTHONPATH="$PWD:${PYTHONPATH:-}" VLLM_WORKER_MULTIPROC_METHOD=spawn
export LD_LIBRARY_PATH="$(ls -d "$BASE"/cuda-compat/usr/local/cuda-*/compat | tail -1):${LD_LIBRARY_PATH:-}"
set +u; source "$BASE/env.sh"; set -u
module load gcc/12.2.0
ulimit -c 0
unset ROCR_VISIBLE_DEVICES
RESULTS=output_logs/eval; mkdir -p "$RESULTS"
gpu=0
for SET in $SETS; do
  OUT="$RESULTS/base_$(basename "$MODEL")_$(basename "$SET")_n$EVAL_N.json"
  [ -f "$OUT" ] && { echo "exists: $OUT"; continue; }
  ( export CUDA_VISIBLE_DEVICES=$gpu VLLM_CACHE_ROOT="$BASE/cache/vllm_base_${SLURM_JOB_ID}_$gpu" \
           TRITON_CACHE_DIR="$BASE/cache/triton_base_${SLURM_JOB_ID}_$gpu"
    python scripts/eval_code.py run --model "$MODEL" --data "$SET/test.parquet" --n "$EVAL_N" --out "$OUT" \
      > "${OUT%.json}.log" 2>&1 && echo "done: $OUT" || echo "FAILED: $SET (see ${OUT%.json}.log)" ) &
  gpu=$((gpu + 1))
done
wait
rm -rf "$BASE"/cache/vllm_base_${SLURM_JOB_ID}_* "$BASE"/cache/triton_base_${SLURM_JOB_ID}_*
