#!/usr/bin/env python3
"""Pre-registered comparison (recap_fixed/PREREG.md): fixed labels vs label-only control, same 12 boards x 3 runs.
Differences (fixed - control) with 95% percentile bootstrap CIs, resampling runs within each board for each model
independently (10,000 reps). Reads results/eval_s100_episodes.csv; writes results/recap_fixed_vs_control.csv.
Other pairs (not pre-registered): compare.py <ckpt A> <ckpt B> <out name>, e.g. round 2 vs round 1."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[1] / "reward_analysis/results"
d = pd.read_csv(R / "eval_s100_episodes.csv")
CA, CB, NAME = sys.argv[1:4] if len(sys.argv) > 3 else ("xvla-recap-fixed-ckpt", "xvla-recap-v2labels-ckpt", "recap_fixed_vs_control")
A, B = d[d.checkpoint == CA], d[d.checkpoint == CB]
stats = {"correct-port episodes": lambda g: (g.inserted == "correct").sum(),
         "wrong-port episodes": lambda g: (g.inserted == "wrong").sum(),
         "mean official score": lambda g: g.official_score.mean(),
         "median lateral offset mm": lambda g: g.lateral_mm.median(),
         "median axial offset mm": lambda g: g.axial_mm.median(),
         "mean score, SC boards": lambda g: g[g.port_type == "sc"].official_score.mean(),
         "mean score, SFP boards": lambda g: g[g.port_type == "sfp"].official_score.mean()}
rng = np.random.default_rng(0)
def resample(g):
    return pd.concat([b.iloc[rng.integers(0, len(b), len(b))] for _, b in g.groupby("board")])
draws = {k: [] for k in stats}
for _ in range(10000):
    a, b = resample(A), resample(B)
    for k, f in stats.items():
        draws[k].append(f(a) - f(b))
rows = [{"metric": k, "fixed": round(float(f(A)), 2), "control": round(float(f(B)), 2), "diff": round(float(f(A) - f(B)), 2),
         "ci_low": round(float(np.percentile(draws[k], 2.5)), 2), "ci_high": round(float(np.percentile(draws[k], 97.5)), 2)}
        for k, f in stats.items()]
out = pd.DataFrame(rows); out.to_csv(R / f"{NAME}.csv", index=False)
print(f"A = {CA} (column fixed), B = {CB} (column control); n = {len(A)} / {len(B)}"); print(out.to_string(index=False))
met = rows[0]["diff"] >= 3 and rows[0]["ci_low"] > 0
print("pre-registered rule (correct-port diff >= 3 of 36 and CI excludes 0):", "MET" if met else "NOT MET")
