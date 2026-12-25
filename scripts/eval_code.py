"""Evaluates a model on a C function test set: format, compiles, passes all tests, and the training reward.

python scripts/eval_code.py run --model PATH --data datasets/<name>/test.parquet --out results/base.json
python scripts/eval_code.py compare results/base.json results/trained.json --plot results/compare.png
"""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from verl.utils.reward_score.feedback.c_code import COMPILE_WEIGHT, TEST_WEIGHT
from verl.utils.reward_score.feedback.reward_functions import (format_problem, extract_code_from_response,
                                                               run_function_tests)

METRICS = ["format_ok", "compiles", "all_tests", "reward", "truncated"]
WORKERS = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "16")) // 2)


def evaluate_response(response: str, test_main: str, num_tests: int, language: str = "c", strict: bool = True,
                      allowed_calls=()) -> dict:
    """Each stage of the training reward, scored separately."""
    code, _ = extract_code_from_response(response)
    tests = run_function_tests(code, test_main, num_tests, language, strict, allowed_calls=allowed_calls)
    compiles, pass_rate = tests["compiled"], tests["pass_rate"]
    return {
        "format_ok": float(not format_problem(response)),   # one closed code block, nothing after it
        "compiles": float(compiles),
        "all_tests": float(pass_rate == 1.0),
        "reward": compiles * (COMPILE_WEIGHT + TEST_WEIGHT * pass_rate),   # the training reward
    }


PASS_KS = (1, 4, 8, 16)
PASS_METRICS = ("all_tests",)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples of which c are correct (Chen et al. 2021): 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def _summary(samples: list[dict], n: int) -> dict:
    df = pd.DataFrame(samples)
    summary = {f"{m}/mean@{n}": df[m].mean() for m in METRICS if m in df}
    for m in PASS_METRICS:
        if m not in df:
            continue
        per_problem = df.groupby("problem")[m].agg(["size", "sum"])
        for k in PASS_KS:
            if k <= n:
                summary[f"{m}/pass@{k}"] = float(per_problem.apply(
                    lambda r: pass_at_k(int(r["size"]), int(round(r["sum"])), k) if k <= r["size"] else float("nan"),
                    axis=1).mean())
    summary["problems"] = df["problem"].nunique()
    return summary


def run(args) -> None:
    from vllm import LLM, SamplingParams
    data = pd.read_parquet(args.data)
    llm = LLM(model=args.model, tokenizer=args.tokenizer or args.model, seed=args.seed,
              tensor_parallel_size=args.tp, max_model_len=args.max_model_len, gpu_memory_utilization=0.85)
    params = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)
    outputs = llm.chat([[dict(m) for m in p] for p in data["prompt"]], params, chat_template_kwargs={"enable_thinking": False})

    jobs = []
    for i, (row, out) in enumerate(zip(data.itertuples(), outputs)):
        tests = json.loads(row.reward_model["ground_truth"])
        strict = row.data_source not in ("mceval_c", "humaneval_c")  # these may need library functions (malloc, ...)
        allowed = tuple(tests.get("allowed_calls", ()))   # set by the dataset (prompt mode code_libc)
        jobs += [(i, c.text, tests["test_main"], int(tests["num_tests"]), strict, allowed, c.finish_reason == "length")
                 for c in out.outputs]
    with ThreadPoolExecutor(WORKERS) as pool:
        scores = list(pool.map(lambda j: {**evaluate_response(*j[1:4], args.language, j[4], j[5]),
                                          "truncated": float(j[6])}, jobs))   # hit --max-tokens
    samples = [{"problem": i, "response": text, **s} for (i, text, *_), s in zip(jobs, scores)]

    result = {"model": args.model, "n": args.n, "temperature": args.temperature, "top_p": args.top_p,
              "summary": _summary(samples, args.n), "samples": samples}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result["summary"], indent=1))


def _per_problem(samples: list[dict], metric: str, k: int) -> pd.Series:
    """pass@k of one metric for each problem (index: problem number in the dataset)."""
    g = pd.DataFrame(samples).groupby("problem")[metric].agg(["size", "sum"])
    return g.apply(lambda r: pass_at_k(int(r["size"]), int(round(r["sum"])), k) if k <= r["size"] else float("nan"),
                   axis=1)


def _groups(specs: list[str]) -> dict[str, list[str]]:
    """'label=a.json,b.json' (one run per seed) or a single 'a.json' (label: its file name)."""
    groups = {}
    for spec in specs:
        label, _, paths = spec.rpartition("=")
        paths = paths.split(",")
        groups[label or os.path.basename(paths[0]).removesuffix(".json")] = paths
    return groups


def _bootstrap_ci(groups: dict[str, "np.ndarray"], ref: str, boot: int, seed: int = 0) -> pd.DataFrame:
    """Each group: array seeds x problems. Paired bootstrap over problems (the same problems for every group), and
    over seeds within each group, of the difference in mean score to the reference group."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n_problems = groups[ref].shape[1]
    idx = rng.integers(n_problems, size=(boot, n_problems))

    def resampled_means(a):
        per_problem = a[rng.integers(a.shape[0], size=(boot, a.shape[0]))].mean(axis=1)   # boot x problems
        return np.take_along_axis(per_problem, idx, axis=1).mean(axis=1)

    ref_means = resampled_means(groups[ref])
    rows = {}
    for label, a in groups.items():
        if label == ref:
            continue
        d = resampled_means(a) - ref_means
        observed = a.mean() - groups[ref].mean()
        rows[label] = {"diff": observed, "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                       "p_two_sided": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))}
    return pd.DataFrame(rows).T


def compare(args) -> None:
    import numpy as np
    groups = _groups(args.results)
    loaded = {label: [json.load(open(p)) for p in paths] for label, paths in groups.items()}
    # recomputed from the samples, so results written before a metric was added get it too; seeds averaged
    table = pd.DataFrame({label: pd.DataFrame([_summary(r["samples"], r["n"]) for r in runs]).mean()
                          for label, runs in loaded.items()})
    print(table.round(3).to_string())

    # Noise: spread across seeds, and paired bootstrap confidence intervals over problems (and seeds)
    ref = args.ref or next(iter(loaded))
    for k in args.k:
        scores = {}
        for label, runs in loaded.items():
            per_seed = [_per_problem(r["samples"], args.metric, k) for r in runs]
            scores[label] = pd.concat(per_seed, axis=1).T   # seeds x problems
        common = sorted(set.intersection(*(set(s.columns) for s in scores.values())))
        arrays = {label: s[common].to_numpy(dtype=float) for label, s in scores.items()}
        print(f"\n{args.metric} pass@{k} on {len(common)} common problems")
        spread = pd.DataFrame({label: {"seeds": a.shape[0], "mean": a.mean(),
                                       "sd_across_seeds": a.mean(axis=1).std(ddof=1) if a.shape[0] > 1 else np.nan}
                               for label, a in arrays.items()}).T
        print(spread.round(4).to_string())
        print(f"difference to {ref} (95% paired bootstrap, {args.boot} resamples):")
        print(_bootstrap_ci(arrays, ref, args.boot).round(4).to_string())

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        ax = table.drop("problems").plot.bar(figsize=(10, 4), rot=30, ylim=(0, 1))
        ax.set_ylabel("fraction of samples")
        ax.figure.tight_layout()
        ax.figure.savefig(args.plot, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--tokenizer")
    r.add_argument("--data", default="datasets/code_v3/test.parquet")
    r.add_argument("--out", required=True)
    r.add_argument("--language", default="c")
    r.add_argument("--n", type=int, default=4)
    r.add_argument("--temperature", type=float, default=0.6)
    r.add_argument("--top-p", type=float, default=0.95)
    r.add_argument("--max-tokens", type=int, default=12288)   # as in training (data.max_response_length)
    r.add_argument("--max-model-len", type=int, default=14848)
    r.add_argument("--tp", type=int, default=1)
    r.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("results", nargs="+", help="result files, or label=seed1.json,seed2.json,... for several seeds")
    c.add_argument("--ref", help="label to compare against (default: the first)")
    c.add_argument("--metric", default="all_tests", choices=PASS_METRICS)
    c.add_argument("--k", type=int, nargs="+", default=[1], help="pass@k values for the confidence intervals")
    c.add_argument("--boot", type=int, default=10000, help="bootstrap resamples")
    c.add_argument("--plot")
    args = parser.parse_args()
    run(args) if args.command == "run" else compare(args)


if __name__ == "__main__":
    main()