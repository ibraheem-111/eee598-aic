#!/usr/bin/env python3
"""Pre-registered DSRL ±5 verdict (dsrl/PREREG.md). Reads reward_analysis/results/eval_s100_episodes.csv (12 boards
x 3 runs per checkpoint, deterministic actor). Pooled ±5 = the three seeds' 108 episodes. 95% percentile bootstrap
CIs, runs resampled within board for each checkpoint (each seed separately) independently, 10,000 reps.
Also reports the Nov 15 ±1.5 agent vs v4: evaluated as the reference, NOT pre-registered as a hypothesis.
Writes reward_analysis/results/dsrl_b5_verdict.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[1] / "reward_analysis/results"
d = pd.read_csv(R / "eval_s100_episodes.csv")
V4, SEEDS, NOV15 = "xvla-aic-v4", [f"dsrl-xvla-b5-s{i}" for i in range(3)], "dsrl-xvla-b1.5-nov15"
rng = np.random.default_rng(0)
def resample(g):
    return pd.concat([b.iloc[rng.integers(0, len(b), len(b))] for _, b in g.groupby("board")])
def pooled(gs):
    return pd.concat([resample(g) for g in gs])
g = {c: d[d.checkpoint == c] for c in [V4, NOV15] + SEEDS}
assert all(len(x) == 36 for x in g.values()), {c: len(x) for c, x in g.items()}
m = lambda x: x.official_score.mean()
draws = {"pooled ±5 - v4": [], "Nov 15 ±1.5 - v4": []}
for _ in range(10000):
    v = resample(g[V4])
    draws["pooled ±5 - v4"].append(m(pooled([g[s] for s in SEEDS])) - m(v))
    draws["Nov 15 ±1.5 - v4"].append(m(resample(g[NOV15])) - m(v))
point = {"pooled ±5 - v4": m(pd.concat([g[s] for s in SEEDS])) - m(g[V4]), "Nov 15 ±1.5 - v4": m(g[NOV15]) - m(g[V4])}
rows = [{"comparison": k, "diff": round(point[k], 2), "ci_low": round(float(np.percentile(v, 2.5)), 2),
         "ci_high": round(float(np.percentile(v, 97.5)), 2),
         "pre_registered": k.startswith("pooled")} for k, v in draws.items()]
rows += [{"comparison": f"{s} mean score", "diff": round(m(g[s]), 2), "ci_low": None, "ci_high": None,
          "pre_registered": True} for s in SEEDS]
out = pd.DataFrame(rows); out.to_csv(R / "dsrl_b5_verdict.csv", index=False); print(out.to_string(index=False))
seeds_ok = all(m(g[s]) > m(g[V4]) for s in SEEDS); ci_ok = rows[0]["ci_low"] > 0 or rows[0]["ci_high"] < 0
print(f"v4 mean {m(g[V4]):.1f}; all 3 seeds above v4: {seeds_ok}; pooled CI excludes 0: {ci_ok}")
print("pre-registered verdict:", "±5 helps" if seeds_ok and ci_ok and point["pooled ±5 - v4"] > 0
      else "no detectable improvement at ±5, 3 seeds")
