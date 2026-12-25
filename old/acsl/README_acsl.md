# C / ACSL experiments (our additions to SDPO)

This repo is the SDPO code (upstream: lasgroup/SDPO, see `README.md`) with a C-code task added: the model writes a
C function (later with an ACSL contract), and the reward compiles it, runs tests and, with ACSL, proves it with
Frama-C/WP. We compare GRPO, SDPO and SDPO with environment feedback, set up as in §3 of the SDPO paper
(disjoint train/test problems). Datasets are built in `../make_dataset` (see its README).

## Run

```bash
# Training (+ evaluation of the best checkpoint on the test split and EVAL_SETS afterwards)
TASK=datasets/code_v3 MODEL=.../models/Qwen3-8B EXPERIMENT=my_run \
    sbatch [--nodes=2] run_v3.sh code_grpo_v3|code_sdpo_v3|code_sdpo_fb_v3 [hydra overrides]

# Base-model evaluation with the same settings and file names (then run_v3.sh can use BASE_EVAL=0)
MODEL=.../models/Qwen3-4B SETS="datasets/code_v3 datasets/mceval_c datasets/humaneval_c" sbatch run_eval_base_v3.sh
```

Settings: training rollouts at temperature 1.0, top_p 1, max 8192 response tokens, no thinking; validation and
evaluation at temperature 0.6, top_p 0.95, n=16.

## Where things are

| What | Where |
|---|---|
| Task reward | `verl/utils/reward_score/feedback/acsl.py` (entry point), `reward_functions.py` (compile, tests, Frama-C/WP, libc allowlist + headers). Without verification: `compiles * (0.1 + 0.9 * test pass rate)` |
| Configs | `verl/trainer/config/code_grpo_v3.yaml` (→ `acsl_grpo` → `baseline_grpo`), `code_sdpo_v3.yaml` (→ `code_sdpo_gen` → `sdpo`, no feedback), `code_sdpo_fb_v3.yaml` (SDPO + environment feedback). `acsl_grpo.yaml`, `code_sdpo_gen.yaml` and `code_sdpo_gen_fb.yaml` are the round-2 configs (the v3 ones build on the first two); `acsl.yaml` (SDPO with Frama-C feedback) is the starting point for the ACSL runs |
| Validation metrics | `verl/trainer/ppo/metric_utils.py`: adds unbiased `pass@k` (e.g. `val-aux/acsl/solved/pass@4`) |
| Evaluation | `scripts/eval_acsl.py run` (sample + score) and `compare` (base vs trained, with pass@1/4/8/16); `scripts/bootstrap_compare.py` (bootstrap CIs, round-2 analysis) |
| Datasets | `datasets/code_v3` (current: train 268 / val 23 / test 35, + `difficulty.tsv`), `code_v3_pilot4b` (pilot subset, see its `README.txt`), `acsl_code` (earlier split, kept as split source), `mceval_c`, `humaneval_c` (extra evaluation sets), `sciknoweval`, `tooluse` (upstream); older ones in `datasets/old/` |
| Results | `output_logs/<experiment>/` (training.log, rollouts, validation, wandb), `output_logs/eval/` (base/trained evaluation JSONs), `output_logs/analysis/` (ad-hoc analyses, e.g. 27B solvability) |
| Logs, checkpoints | `slurm_logs/`; `checkpoints` → `/leonardo_scratch/large/userexternal/alokrant/sdpo_checkpoints` |
| No longer used | `old/` (`run_acsl.sh` – the round-1/2 runner that `run_v3.sh` replaces; `run_eval_base_newenv.sh` – Qwen3.5 base evals; hydra `outputs/`, `input.cnf`) |

## Environments

- `../sdpo_verl_env` – training and evaluation.
- `../gen_env` – newer vLLM (Qwen3.6-27B), used by the data tools in `../make_dataset`.
- Frama-C and provers: `source ../env.sh`; tests compile with `module load gcc/12.2.0`.
