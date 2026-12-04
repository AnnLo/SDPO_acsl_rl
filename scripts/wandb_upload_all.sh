#!/bin/bash
#SBATCH --job-name=wandb-upload-sdpo
#SBATCH --account=AIFAC_F02_1251
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/leonardo_work/AIFAC_F02_1251/anna/SDPO_acsl_rl/slurm_logs/wandb-upload-sdpo-%j.out
# Uploads every SDPO experiment whose output_logs/<experiment>/training.log changed in the last
# RECENT_MIN minutes (default 2 days) to W&B, every 10 min; resubmits itself before the 4 h limit.
#   sbatch scripts/wandb_upload_all.sh
#   sbatch --export=ALL,EXPERIMENTS="sdpo_code_noverify other_exp" scripts/wandb_upload_all.sh
# Stop with: scancel -n wandb-upload-sdpo
R=/leonardo_work/AIFAC_F02_1251/anna/SDPO_acsl_rl
PROJECT=${PROJECT:-sdpo_code_no_acsl_rl}                  # W&B project
RECENT_MIN=${RECENT_MIN:-2880}
source /leonardo_work/AIFAC_F02_1251/anna/env.sh
source /leonardo_work/AIFAC_F02_1251/anna/sdpo_verl_env/bin/activate              # adjust if the env lives elsewhere
U=$R/scripts/upload_verl_log_to_wandb.py

end=$(( $(date +%s) + 3*3600 + 45*60 ))
while [ "$(date +%s)" -lt "$end" ]; do
  if [ -n "${EXPERIMENTS:-}" ]; then
    LOGS=$(for e in $EXPERIMENTS; do echo "$R/output_logs/$e/training.log"; done)
  else
    LOGS=$(find "$R/output_logs" -mindepth 2 -maxdepth 2 -name training.log -mmin -"$RECENT_MIN")
  fi
  for log in $LOGS; do
    [ -f "$log" ] || continue
    exp=$(basename "$(dirname "$log")")
    python "$U" --logs "$log" --id "${exp}_log" --name "$exp" --project "$PROJECT"
  done
  date; sleep 600
done
sbatch --export=ALL "$R/scripts/wandb_upload_all.sh"