#!/bin/bash
#SBATCH --job-name=sdpo-verl
#SBATCH --account=AIFAC_F02_1251
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=06:00:00
#SBATCH --output=/leonardo_work/AIFAC_F02_1251/anna/SDPO_acsl_rl/slurm_logs/%x-%j.out
# Training run: after training it evaluates the best checkpoint (trainer.save_best, best.json) and the
# latest one, instead of only the latest.
# Usage: TASK=datasets/code_v3 MODEL=... [SEED=2] EXPERIMENT=... sbatch [--nodes=2] run_v3.sh code_grpo_v3|code_sdpo_v3|code_sdpo_fb_v3 [hydra overrides]
# Evaluates the base model before training and the last checkpoint after, on the test split of $TASK and on every
# set in EVAL_SETS (default: McEval C). Base results are computed once per model and evaluation set. EVAL=0 skips all.
set -euo pipefail

BASE=/leonardo_work/AIFAC_F02_1251/anna
CONFIG=${1:?config name}; shift
SEED=${SEED:-}                                 # run seed (problem order, mini-batch shuffle); empty: problem order unseeded
export EXPERIMENT=${EXPERIMENT:-"${CONFIG}${SEED:+_seed$SEED}_$(date +%Y%m%d)_${SLURM_JOB_ID:-local}"}
export TASK=${TASK:-datasets/code_v3} USER=${USER:-$(whoami)}
MODEL=${MODEL:-$BASE/models/Qwen3-8B}
EVAL=${EVAL:-1}
EVAL_SETS=${EVAL_SETS:-"datasets/mceval_c"}   # extra evaluation sets (folders with test.parquet), space-separated
EVAL_N=${EVAL_N:-16}                          # samples per problem in the evaluations
BASE_EVAL=${BASE_EVAL:-1}                     # 0: do not evaluate the base model here (e.g. run_eval_base_v3.sh does)

cd "$BASE/SDPO_acsl_rl"
mkdir -p "output_logs/$EXPERIMENT"
exec > >(tee -a "output_logs/$EXPERIMENT/training.log") 2>&1
trap 'echo "FAILED (exit $?) at line $LINENO: $BASH_COMMAND"' ERR

# Environment: sdpo_verl_env (vLLM 0.11, Qwen3) or sdpo_verl_env35 (vLLM 0.32, transformers 5: Qwen3.5, Gemma 4)
VENV=${VENV:-sdpo_verl_env35}
source "$BASE/$VENV/bin/activate"
if [ "$VENV" = sdpo_verl_env35 ]; then
  export VERL_TEXT_ONLY=${VERL_TEXT_ONLY:-1}   # vision-language checkpoints (Qwen3.5, Gemma 4) as text models
  export VERL_CHUNKED_LOGITS=${VERL_CHUNKED_LOGITS:-1}   # no full (seq, vocab) logits: verl/utils/chunked_logits.py
  # flash-attn with padding removed (verl/utils/chunked_logits.py forward_packed, not verl's use_remove_padding)
  export VERL_PACK_SEQS=${VERL_PACK_SEQS:-1}
  ATTN=${ATTN:-flash_attention_2}
  ENV_ARGS="+actor_rollout_ref.model.override_config.attn_implementation=$ATTN actor_rollout_ref.model.use_remove_padding=False"
else
  ENV_ARGS=""
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME="$BASE/cache/hf"
# Keep every compile cache out of the small $HOME quota
export XDG_CACHE_HOME="$BASE/cache" TRITON_CACHE_DIR="$BASE/cache/triton" VLLM_CACHE_ROOT="$BASE/cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="$BASE/cache/inductor_$SLURM_JOB_ID" FLASHINFER_WORKSPACE_BASE="$BASE/cache" VLLM_USE_FLASHINFER_SAMPLER=0
# Compute nodes have no internet: wandb logs offline into $WANDB_DIR; sync it live from a login node with
#   scripts/wandb_live_sync.sh output_logs/<experiment>/wandb
export WANDB_MODE=${WANDB_MODE:-offline} WANDB_DIR="$PWD/output_logs/$EXPERIMENT"
export PYTHONUNBUFFERED=1 VLLM_USE_V1=1 PYTHONPATH="$PWD:${PYTHONPATH:-}"
export RAY_TMPDIR="${TMPDIR:-/tmp}/ray_$SLURM_JOB_ID"
export LD_LIBRARY_PATH="$(ls -d "$BASE"/cuda-compat/usr/local/cuda-*/compat | tail -1):${LD_LIBRARY_PATH:-}"
set +u; source "$BASE/env.sh"; set -u
module load gcc/12.2.0
ulimit -c 0
unset ROCR_VISIBLE_DEVICES   # set by Slurm; verl refuses it next to CUDA_VISIBLE_DEVICES
EVAL_ENV="env VLLM_WORKER_MULTIPROC_METHOD=spawn"   # vLLM 0.11 forks its engine, which fails once CUDA is initialised

RESULTS=output_logs/eval
mkdir -p "$RESULTS"
SETS="$TASK $EVAL_SETS"                    # the training task's test split first, then the extra sets
VAL_ARGS=()
if [ -f "${TASK}_always/val.parquet" ]; then   # always-solved problems (forgetting check), own data_source
  VAL_ARGS=("data.val_files=[\"$PWD/$TASK/val.parquet\",\"$PWD/${TASK}_always/val.parquet\"]")
  SETS="$TASK ${TASK}_always $EVAL_SETS"
fi
for SET in $SETS; do
  [ -f "$SET/test.parquet" ] || { echo "Missing $SET/test.parquet"; exit 1; }
done
echo "task: $TASK   eval sets: $SETS   experiment: $EXPERIMENT"

# Base model, once per model and evaluation set (the set's name is in the file name, so different datasets or
# prompt modes get their own base result)
if [ "$EVAL" = 1 ] && [ "$BASE_EVAL" = 1 ]; then
  for SET in $SETS; do
    BASE_RESULT="$RESULTS/base_$(basename "$MODEL")_$(basename "$SET")_n$EVAL_N.json"
    [ -f "$BASE_RESULT" ] || $EVAL_ENV python scripts/eval_code.py run --model "$MODEL" --data "$SET/test.parquet" \
      --n "$EVAL_N" --out "$BASE_RESULT"
  done
fi

RAY_ARGS="ray_kwargs.ray_init.num_cpus=$SLURM_CPUS_PER_TASK"
if [ "${SLURM_NNODES:-1}" -gt 1 ]; then   # Ray cluster over all nodes: head on this node, a worker on each other one
  NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
  HEAD=${NODES[0]}
  ray start --head --port=6379 --num-cpus=$SLURM_CPUS_PER_TASK --num-gpus=4
  srun --nodes=$((SLURM_NNODES - 1)) --ntasks-per-node=1 --nodelist="$(IFS=,; echo "${NODES[*]:1}")" \
    --gres=gpu:4 --cpus-per-task=$SLURM_CPUS_PER_TASK \
    bash -c "unset ROCR_VISIBLE_DEVICES; ray start --address=$HEAD:6379 --num-cpus=$SLURM_CPUS_PER_TASK --num-gpus=4 --block" &
  sleep 30
  export RAY_ADDRESS=$HEAD:6379
  RAY_ARGS="trainer.nnodes=$SLURM_NNODES"   # num_cpus is not allowed when joining a running Ray cluster
fi

SEED_ARGS=""
if [ -n "$SEED" ]; then SEED_ARGS="data.seed=$SEED actor_rollout_ref.actor.data_loader_seed=$SEED"; fi
echo "seed: ${SEED:-unset}"
python -m verl.trainer.main_ppo --config-name "$CONFIG" \
  $RAY_ARGS $SEED_ARGS $ENV_ARGS "${VAL_ARGS[@]}" actor_rollout_ref.model.path="$MODEL" \
  trainer.rollout_data_dir="$PWD/output_logs/$EXPERIMENT/rollouts" \
  trainer.validation_data_dir="$PWD/output_logs/$EXPERIMENT/validation" "$@"
[ "${SLURM_NNODES:-1}" -gt 1 ] && ray stop

CKPT="checkpoints/$EXPERIMENT"
if [ "$EVAL" = 1 ] && [ -f "$CKPT/latest_checkpointed_iteration.txt" ]; then
  LATEST=$(cat "$CKPT/latest_checkpointed_iteration.txt")
  BEST=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('step', ''))" "$CKPT/best.json" 2>/dev/null || true)
  [ -f "$CKPT/best.json" ] && echo "best.json: $(cat "$CKPT/best.json" | tr -d '\n')"
  for STEP in $(printf "%s\n" $BEST $LATEST | awk '!seen[$0]++'); do
    [ -d "$CKPT/global_step_$STEP/actor" ] || { echo "No checkpoint for step $STEP"; continue; }
    HF="$CKPT/global_step_$STEP/hf"
    [ -d "$HF" ] || python -m verl.model_merger merge --backend fsdp \
      --local_dir "$CKPT/global_step_$STEP/actor" --target_dir "$HF"
    for SET in $SETS; do
      NAME=$(basename "$SET")
      BASE_RESULT="$RESULTS/base_$(basename "$MODEL")_${NAME}_n$EVAL_N.json"
      TRAINED="$RESULTS/${EXPERIMENT}_step${STEP}_$NAME.json"
      $EVAL_ENV python scripts/eval_code.py run --model "$HF" --tokenizer "$MODEL" --data "$SET/test.parquet" \
        --n "$EVAL_N" --out "$TRAINED"
      if [ -f "$BASE_RESULT" ]; then
        echo "=== $NAME: base vs. step $STEP"
        python scripts/eval_code.py compare "$BASE_RESULT" "$TRAINED" --plot "${TRAINED%.json}.png"
      else
        echo "=== $NAME: no base result ($BASE_RESULT) yet; compare later with scripts/eval_code.py compare"
      fi
    done
  done
fi
echo "Done"
