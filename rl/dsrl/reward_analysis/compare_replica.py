#!/usr/bin/env python3
"""Per-episode check of the scorer replica (reward_features.py) against the engine's official scoring.yaml.

Episodes recorded by RunResidualRL (AIC_RECORD_DIR) in one rl_train.sh round are matched to the round's
scoring.yaml trials by time order (trial_1 = earliest episode folder).

    python reward_analysis/compare_replica.py --scoring <round>/scoring.yaml --episodes <AIC_RECORD_DIR>
    (repeat --scoring/--episodes pairs for several rounds)
Writes results/replica_vs_official.csv and prints per-term differences.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward_features import episode_features, load_episode  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
TERMS = {"tier3": ("tier_3",), "duration": ("tier_2", "duration"), "efficiency": ("tier_2", "trajectory efficiency"),
         "smoothness": ("tier_2", "trajectory smoothness"), "force": ("tier_2", "insertion force"),
         "contacts": ("tier_2", "contacts")}
REPLICA = {"tier3": "tier3", "duration": "bonus_duration", "efficiency": "bonus_efficiency",
           "smoothness": "bonus_jerk", "force": "force_pen"}


def official(trial):
    out = {"total": None}
    for k, path in TERMS.items():
        node = trial
        try:
            node = node[path[0]] if len(path) == 1 else node[path[0]]["categories"][path[1]]
            out[k] = float(node["score"])
        except (KeyError, TypeError):
            out[k] = np.nan
    out["total"] = sum(float(trial[t]["score"]) for t in ("tier_1", "tier_2", "tier_3") if t in trial)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scoring", type=Path, action="append", required=True)
    ap.add_argument("--episodes", type=Path, action="append", required=True)
    a = ap.parse_args()
    rows = []
    for sc, epdir in zip(a.scoring, a.episodes):
        y = yaml.safe_load(sc.read_text())
        trials = sorted((k for k in y if k.startswith("trial_")), key=lambda k: int(k.split("_")[1]))
        eps = sorted(p.parent for p in epdir.rglob("rl_steps.json"))
        if len(eps) != len(trials):
            print(f"!! {sc}: {len(trials)} trials but {len(eps)} episodes under {epdir}; matching the first "
                  f"{min(len(eps), len(trials))} by order")
        for tk, ep in zip(trials, eps):
            _, e = episode_features(load_episode(ep))
            o = official(y[tk])
            row = {"scoring": str(sc), "trial": tk, "episode": ep.name, "inserted": e["inserted"],
                   "official_total": o["total"], "replica_total": e["score_replica"]}
            for k in TERMS:
                row[f"official_{k}"] = o[k]
                row[f"replica_{k}"] = e[REPLICA[k]] if k in REPLICA else 0.0
            rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "replica_vs_official.csv", index=False)
    print(f"{len(df)} episodes")
    for k in ["total", *TERMS]:
        diff = df[f"replica_{k}"] - df[f"official_{k}"]
        print(f"  {k:11s} mean |replica - official| = {diff.abs().mean():6.2f}   max = {diff.abs().max():6.2f}")


if __name__ == "__main__":
    main()
