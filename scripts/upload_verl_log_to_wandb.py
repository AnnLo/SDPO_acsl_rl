"""Incrementally upload a verl training log (lines "step:N - key:value - key:value ...") to W&B.

Every metric line carries its own step, so resumed / chained jobs need no special handling:
later lines for the same step overwrite earlier ones. Only steps that are not in W&B yet are
uploaded, so the script is safe to run again and again. A small local state file remembers the
last uploaded step, so runs without new steps exit without contacting W&B.

  python upload_verl_log_to_wandb.py --logs output_logs/sdpo_code_noverify/training.log \
         --id sdpo_code_noverify_log --name sdpo_code_noverify --project <project>
"""
import argparse
import glob
import json
import os
import re

p = argparse.ArgumentParser()
p.add_argument("--logs", required=True, help="glob of the run's log file(s)")
p.add_argument("--id", required=True)
p.add_argument("--name", required=True)
p.add_argument("--project", required=True)
p.add_argument("--entity", default=None)
p.add_argument("--state_dir", default=os.path.expanduser("~/.cache/verl_wandb_upload"))
a = p.parse_args()

LINE = re.compile(r"(?:^|\s)step:(\d+) - (.*)$")
NP = re.compile(r"^np\.\w+\((.*)\)$")          # np.float64(0.28) / np.int32(2) -> 0.28 / 2


def value(v):
    v = v.strip()
    m = NP.match(v)
    if m:
        v = m.group(1)
    try:
        return float(v)
    except ValueError:
        return None


points = {}                                     # step -> {metric: value}
for f in sorted(glob.glob(a.logs)):
    text = open(f, errors="replace").read()
    lines = text.split("\n")
    if not text.endswith("\n"):
        lines = lines[:-1]                      # last line may still be being written
    for line in lines:
        m = LINE.search(line)
        if not m:
            continue
        d = points.setdefault(int(m.group(1)), {})
        for item in m.group(2).split(" - "):
            if ":" not in item:
                continue
            k, v = item.split(":", 1)
            x = value(v)
            if x is not None:
                d[k.strip()] = x
if not points:
    raise SystemExit(f"{a.id}: no 'step:N - ...' lines in {a.logs}")

state_file = os.path.join(a.state_dir, f"{a.project}__{a.id}.json")
last = json.load(open(state_file))["step"] if os.path.exists(state_file) else -1
if max(points) <= last:
    print(f"{a.id}: nothing new (up to step {last})")
    raise SystemExit(0)

import wandb  # noqa: E402  (only imported when there is something to upload)

run = wandb.init(project=a.project, entity=a.entity, id=a.id, name=a.name, resume="allow")
wandb.define_metric("step")
wandb.define_metric("*", step_metric="step")
done = int(run.summary.get("step", -1) if run.summary.get("step") is not None else -1)
new = [s for s in sorted(points) if s > done]
for s in new:
    wandb.log({**points[s], "step": s})
run.finish()
os.makedirs(a.state_dir, exist_ok=True)
json.dump({"step": max(points)}, open(state_file, "w"))
print(f"{a.id}: {len(new)} new steps (up to step {max(points)}), {run.url}")