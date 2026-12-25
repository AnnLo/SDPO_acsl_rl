#!/bin/bash
# Smoke test of a model in the training setup: two training steps, no validation, checkpoints or evaluation.
# Usage: CONFIG=code_sdpo_fb_v3|code_sdpo_v3|code_grpo_v3 MODEL=.../Qwen3.5-4B sbatch --time=00:40:00 run_smoke.sh [overrides]
CONFIG=${CONFIG:-code_sdpo_fb_v3}
export MODEL=${MODEL:?MODEL} TASK=${TASK:-datasets/code_v3} EVAL=0
export EXPERIMENT=${EXPERIMENT:-smoke_$(basename "$MODEL")_${CONFIG}_${SLURM_JOB_ID}}
exec bash /leonardo_work/AIFAC_F02_1251/anna/SDPO_acsl_rl/run_v3.sh "$CONFIG" \
  trainer.total_training_steps=2 trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 trainer.save_best=False \
  trainer.logger=[console] data.train_batch_size=8 actor_rollout_ref.actor.ppo_mini_batch_size=8 actor_rollout_ref.rollout.n=4 "$@"
