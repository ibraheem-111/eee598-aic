#!/usr/bin/env python3
"""Per-policy counts for the final results slide: episodes, correct / wrong-port insertions and off-limit contacts
(scorer −24 term, `official_contacts`), from the committed eval episode tables. Force (−12) is inside the scorer's
Tier 2 total and is not split out in these tables.

    .venv/bin/python reward_analysis/final_criteria.py   # → results/final_criteria.csv
"""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent / "results"
ROWS = [("Base X-VLA v4 (4 batches)", ["repro", "b15", "rec", "ent"], r"^xvla-aic-v4$"),
        ("Recap v1 retrained, 3 seeds", ["repro"], r"^xvla-recap-v1-repro-s\d-ckpt$"),
        ("DSRL ±1.5, his reward, 6 seeds", ["b15"], r"^dsrl-xvla-b1\.5-s\d$"),
        ("DSRL ±1.5, recommended reward, 6 seeds", ["rec"], r"^dsrl-xvla-b1\.5-rec-s\d$"),
        ("DSRL ±1.5, rec. reward, paper entropy, 3 seeds", ["ent"], r"^dsrl-xvla-b1\.5-rec-ent-s\d$")]
out = []
for name, batches, pat in ROWS:
    d = pd.concat([pd.read_csv(R / f"eval_s100_n12_{b}_episodes.csv") for b in batches])
    d = d[d.checkpoint.str.match(pat)]
    out.append({"policy": name, "batches": "+".join(batches), "checkpoints": d.checkpoint.nunique(), "n": len(d),
                "mean_score": round(d.official_score.mean(), 2), "correct": int((d.inserted == "correct").sum()),
                "wrong": int((d.inserted == "wrong").sum()), "contact_episodes": int((d.official_contacts != 0).sum())})
t = pd.DataFrame(out)
t.to_csv(R / "final_criteria.csv", index=False)
print(t.to_string(index=False))
