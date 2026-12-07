#!/usr/bin/env python3
"""One row of results/master_results.csv from a paired.py output and its per-episode CSV.

    python dsrl/master_row.py --name <row> --paired <paired.py output csv> --episodes <..._episodes.csv> \
        --base <ckpt>... --policy <ckpt>... [--append results/master_results.csv]

Without --append the row is printed as CSV (header + row). Values are rounded to 2 decimals (score per episode,
max 100). correct_port / wrong_port count the policy side's episodes. The per-episode CSV stays the source of truth;
this file only collects aggregates.
"""
import argparse
from pathlib import Path

import pandas as pd

COLS = ["comparison", "batch", "policy", "base", "n_policy_checkpoints", "n_policy_episodes", "n_base_episodes",
        "policy_mean", "base_mean", "diff", "paired_ci_low", "paired_ci_high", "two_way_ci_low", "two_way_ci_high",
        "policy_correct_port", "policy_wrong_port", "episodes_csv"]


def row(name, paired_csv, episodes_csv, base, policy):
    d = pd.read_csv(paired_csv).set_index("method")
    p = d.loc["paired (boards)"]
    two = d.loc["two-way (boards x seeds)"] if "two-way (boards x seeds)" in d.index else None
    e = pd.read_csv(episodes_csv)
    pe = e[e.checkpoint.isin(policy)]
    stem = Path(episodes_csv).name.removesuffix("_episodes.csv")
    r2 = lambda x: None if x is None else round(float(x), 2)
    return {"comparison": name, "batch": stem, "policy": " + ".join(policy), "base": " + ".join(base),
            "n_policy_checkpoints": len(policy), "n_policy_episodes": int(p.n_policy), "n_base_episodes": int(p.n_base),
            "policy_mean": r2(p.policy_mean), "base_mean": r2(p.base_mean), "diff": r2(p["diff"]),
            "paired_ci_low": r2(p.ci_low), "paired_ci_high": r2(p.ci_high),
            "two_way_ci_low": r2(None if two is None else two.ci_low),
            "two_way_ci_high": r2(None if two is None else two.ci_high),
            "policy_correct_port": int((pe.inserted == "correct").sum()),
            "policy_wrong_port": int((pe.inserted == "wrong").sum()),
            "episodes_csv": f"rl/dsrl/reward_analysis/results/{Path(episodes_csv).name}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--paired", type=Path, required=True)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--append", type=Path)
    a = ap.parse_args()
    r = pd.DataFrame([row(a.name, a.paired, a.episodes, a.base, a.policy)], columns=COLS)
    if a.append:
        old = pd.read_csv(a.append) if a.append.exists() else pd.DataFrame(columns=COLS)
        pd.concat([old, r], ignore_index=True).to_csv(a.append, index=False)
        print(f"appended {a.name} to {a.append}")
    else:
        print(r.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
