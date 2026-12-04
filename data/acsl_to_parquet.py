"""Writes datasets/<name>/{train,val,test}.parquet from make_tests.py output (val only with --val-size).
Usage: python data/acsl_to_parquet.py --data /path/to/codenet_with_tests.jsonl --prompt-mode code --name acsl_code --val-size 100
       prompt modes: prove (original prompt, C + ACSL for Frama-C), code (C only, no ACSL)"""
import argparse
import json
import os
import sys

from datasets import Dataset

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # acsl_data_loader.py lives next to this script
from acsl_data_loader import DATASET_PATH, load_and_prep_generated_data_functional
from data.preprocess import write_rowgrouped_large


def to_row(ex, split, data_source):
    tests = json.dumps({"test_main": ex["test_main"], "num_tests": ex["num_tests"]})
    return {"data_source": data_source, "prompt": ex["prompt"], "ability": "code",
            "reward_model": {"style": "rule", "ground_truth": tests},
            "extra_info": {"split": split, "index": ex["problem_id"]}}


ap = argparse.ArgumentParser()
ap.add_argument("--data", default=DATASET_PATH, help="make_tests.py output, e.g. codenet_with_tests.jsonl")
ap.add_argument("--prompt-mode", default="prove", choices=["prove", "code"])
ap.add_argument("--name", default="acsl", help="writes datasets/<name>/{train,test}.parquet")
ap.add_argument("--drop-constant-tests", action="store_true")
ap.add_argument("--val-size", type=int, default=0, help="problems taken from train for validation during training")
ap.add_argument("--exclude", help="file whose lines start with a problem id to drop (e.g. scripts/check_tests.py output)")
args = ap.parse_args()

result = load_and_prep_generated_data_functional(args.drop_constant_tests, args.data, args.prompt_mode)
if result is None:
    sys.exit(f"could not load {args.data}")
train, test = result
splits = {"train": train, "test": test}
if args.val_size:
    parts = train.train_test_split(test_size=args.val_size, seed=42)
    splits.update(train=parts["train"], val=parts["test"])
if args.exclude:   # dropped after splitting, so the remaining problems stay in the same split
    drop = {line.split()[0] for line in open(args.exclude) if line.strip()}
    splits = {split: ds.filter(lambda ex: str(ex["problem_id"]) not in drop) for split, ds in splits.items()}
os.makedirs(f"datasets/{args.name}", exist_ok=True)
for split, ds in splits.items():
    write_rowgrouped_large(Dataset.from_list([to_row(ex, split, "acsl") for ex in ds]),
                           f"datasets/{args.name}/{split}.parquet")
sizes = ", ".join(f"{split} {len(ds)}" for split, ds in splits.items())
print(f"datasets/{args.name}: {sizes} ({args.prompt_mode} prompt, from {args.data})")