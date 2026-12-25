# C code experiments (our additions to SDPO)

This repo is the SDPO code (upstream: lasgroup/SDPO, see `README.md`) with a C-code task added: the model writes a
C function, and the reward compiles it and runs tests. We compare GRPO, SDPO and SDPO with environment feedback on
problems disjoint from the training problems. Datasets are built in `../make_dataset` (see its README).

## Run

```bash
# Training (+ evaluation of the best checkpoint on the test split and EVAL_SETS afterwards)
TASK=datasets/code_v3 MODEL=.../models/Qwen3-8B EXPERIMENT=my_run [SEED=2] \
    sbatch [--nodes=2] run_v3.sh code_grpo_v3|code_sdpo_v3|code_sdpo_fb_v3 [hydra overrides]

# Base-model evaluation with the same settings and file names (then run_v3.sh can use BASE_EVAL=0)
MODEL=.../models/Qwen3-4B SETS="datasets/code_v3 datasets/mceval_c datasets/humaneval_c" sbatch run_eval_base_v3.sh
```

Settings: training rollouts at temperature 1.0, top_p 1, max 8192 response tokens, no thinking; validation and
evaluation at temperature 0.6, top_p 0.95, n=16.

## Where things are

| What | Where |
|---|---|
| Task reward | `verl/utils/reward_score/feedback/c_code.py` (entry point, `verify: False`), `reward_functions.py` (compile, tests, libc allowlist + headers). Reward: `compiles * (0.1 + 0.9 * test pass rate)`. Both files also still hold the old ACSL/Frama-C reward, kept for reference only |
| Configs | one per method, each on top of the paper's base config: `verl/trainer/config/code_grpo_v3.yaml` (→ `baseline_grpo`), `code_sdpo_v3.yaml` (→ `sdpo`, no feedback), `code_sdpo_fb_v3.yaml` (→ `sdpo`, identical to `code_sdpo_v3` plus environment feedback) |
| Validation metrics | `verl/trainer/ppo/metric_utils.py`: adds unbiased `pass@k` (e.g. `val-aux/c_code/solved/pass@4`; the middle part is the dataset's `data_source`) |
| Evaluation | `scripts/eval_code.py run` (sample + score) and `compare` (base vs trained, pass@1/4/8/16, paired bootstrap CIs, seeds) |
| Datasets | `datasets/code_v3` (train 268 / val 23 / test 35, + `difficulty.tsv`), `code_v3_pilot4b` (pilot subset, see its `README.txt`), `mceval_c`, `humaneval_c` (extra evaluation sets), `sciknoweval`, `tooluse` (upstream); older ones in `datasets/old/`. Note: `code_v3*` were built with `data_source: acsl`; new datasets use `c_code`, which the configs' `best_metric` expects |
| Results | `output_logs/<experiment>/` (training.log, rollouts, validation, wandb), `output_logs/eval/` (base/trained evaluation JSONs), `output_logs/analysis/` (ad-hoc analyses, e.g. 27B solvability) |
| Logs, checkpoints | `slurm_logs/`; `checkpoints` → `/leonardo_scratch/large/userexternal/alokrant/sdpo_checkpoints` |
| No longer used | `old/` (`code_sdpo_gen*.yaml` – round-2 configs, now merged into the v3 ones; `run_eval_base_newenv.sh` – Qwen3.5 base evals; hydra `outputs/`, `input.cnf`); `old/acsl/` (ACSL configs, runner, dataset and results, kept for reference) |

## Environments

- `../sdpo_verl_env` – training and evaluation.
- `../gen_env` – newer vLLM (Qwen3.6-27B), used by the data tools in `../make_dataset`.
- Tests compile with `module load gcc/12.2.0`.
