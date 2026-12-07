#!/usr/bin/env python3
"""Policy vs base on the same eval boards, three bootstrap CIs (dsrl/PREREG_b1.5.md, amendment 1).

    .venv/bin/python dsrl/paired.py --episodes <..._episodes.csv> --base xvla-aic-v4 [<ckpt>...] --policy <ckpt> [<ckpt>...] --name <out>

Statistic: mean official score per episode, policy minus base. With several --policy checkpoints (seeds) the policy
side pools them; several --base checkpoints pool the same way (e.g. seeds trained with another reward).
Every board has the same number of episodes per checkpoint, so the overall difference equals the
mean over boards of the per-board difference.
  paired  : cluster bootstrap over boards, PAIRED: resample the 12 boards with replacement; per sampled board,
            (policy mean on that board) - (base mean on that board). Primary (amendment 1).
  unpaired: the earlier method (dsrl/verdict.py): runs resampled within board, each checkpoint independently.
  two-way : boards resampled as in `paired` AND the seeds of each side resampled with replacement (when >= 2), so the
            CI also covers seed-to-seed variation. Added for the 6-seed run; reported, not part of the rule.
Percentile 95% CIs, 10,000 reps, rng seed 0. With 12 clusters the percentile CI is approximate (tends to be narrow).
Writes reward_analysis/results/<name>.csv (or --out-dir/<name>.csv).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "reward_analysis/results"
REPS = 10_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", type=Path, default=R, help="where <name>.csv goes (default reward_analysis/results)")
    a = ap.parse_args()
    d = pd.read_csv(a.episodes)
    bas = {c: d[d.checkpoint == c] for c in a.base}
    base = pd.concat(bas.values())
    pol = {c: d[d.checkpoint == c] for c in a.policy}
    boards = sorted(base.board.unique())
    for c, g in [*bas.items(), *pol.items()]:
        n = g.groupby("board").size()
        assert sorted(n.index) == boards and n.nunique() == 1, f"{c}: unbalanced or missing boards {n.to_dict()}"
    rng = np.random.default_rng(0)
    B = len(boards)
    bm = np.stack([g.groupby("board").official_score.mean().reindex(boards).to_numpy() for g in bas.values()])  # (Sb, B)
    bmean = bm.mean(0)                                                                        # (B,)
    Sb = len(bm)
    smean = np.stack([g.groupby("board").official_score.mean().reindex(boards).to_numpy() for g in pol.values()])  # (S, B)
    S = len(smean)
    point = float((smean.mean(0) - bmean).mean())

    # paired cluster bootstrap over boards
    idx = rng.integers(0, B, (REPS, B))
    paired = (smean.mean(0)[idx] - bmean[idx]).mean(1)
    # two-way: seeds and boards
    two = None
    if S >= 2 or Sb >= 2:
        sidx = rng.integers(0, S, (REPS, S))
        bidx = rng.integers(0, Sb, (REPS, Sb)) if Sb >= 2 else np.zeros((REPS, 1), int)
        two = np.array([(smean[sidx[r]][:, idx[r]].mean(0) - bm[bidx[r]][:, idx[r]].mean(0)).mean() for r in range(REPS)])
    # unpaired, runs within board (earlier method)
    def within(g):
        arr = {b: x.official_score.to_numpy() for b, x in g.groupby("board")}
        return np.array([np.mean([rng.choice(arr[b], len(arr[b])).mean() for b in boards]) for _ in range(REPS)])
    unp = np.mean([within(g) for g in pol.values()], axis=0) - np.mean([within(g) for g in bas.values()], axis=0)

    ci = lambda x: (round(float(np.percentile(x, 2.5)), 2), round(float(np.percentile(x, 97.5)), 2))
    rows = [{"method": "paired (boards)", "diff": round(point, 2), "ci": ci(paired)},
            {"method": "unpaired (runs within board)", "diff": round(point, 2), "ci": ci(unp)}]
    if two is not None:
        rows.append({"method": "two-way (boards x seeds)", "diff": round(point, 2), "ci": ci(two)})
    out = pd.DataFrame([{**r, "ci_low": r["ci"][0], "ci_high": r["ci"][1]} for r in rows]).drop(columns="ci")
    out.insert(0, "base", "+".join(a.base)); out.insert(1, "policy", "+".join(a.policy))
    out["base_mean"] = round(float(bmean.mean()), 2); out["policy_mean"] = round(float(smean.mean()), 2)
    out["boards"] = B; out["n_base"] = len(base); out["n_policy"] = sum(len(g) for g in pol.values())
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out_dir / f"{a.name}.csv", index=False)
    print(out.to_string(index=False))
    if S > 1:
        per = {c: round(float(m.mean()), 2) for c, m in zip(pol, smean)}
        print("per-seed means:", per, f"| above base mean {bmean.mean():.2f}: {sum(v > bmean.mean() for v in per.values())}/{S}")
    pb = pd.DataFrame({"board": boards, "base": bmean.round(1), "policy": smean.mean(0).round(1),
                       "diff": (smean.mean(0) - bmean).round(1)})
    print(pb.to_string(index=False))


if __name__ == "__main__":
    main()
