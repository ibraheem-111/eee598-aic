#!/usr/bin/env python3
"""Exit 0 if an eval job is valid: scoring.yaml has all boards, every trial passed model validation and ran to the
end (no "Task not completed" / "Task execution failed", which come from a policy node that died at startup), and
one episode was recorded per board. Prints the reason otherwise.
    eval/check_job.py <round_dir with scoring.yaml> <episode dir> <n_boards>"""
import sys
from pathlib import Path
import yaml
rnd, rec, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
f = rnd / "scoring.yaml"
if not f.exists():
    sys.exit(print("no scoring.yaml") or 1)
y = yaml.safe_load(f.read_text())
tr = [k for k in y if k.startswith("trial_")]
bad = [k for k in tr if y[k]["tier_1"]["score"] != 1 or any(
    m in y[k]["tier_3"]["message"] for m in ("Task not completed", "Task execution failed"))]
eps = len(list(rec.glob("*/rl_steps.json")))
if len(tr) != n or bad or eps != n:
    sys.exit(print(f"invalid: {len(tr)}/{n} trials, {len(bad)} failed ({bad[:3]}), {eps}/{n} episodes") or 1)
print(f"valid: {n} trials, {eps} episodes")
