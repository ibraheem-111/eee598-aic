#!/usr/bin/env python3
"""One table, one format, for every policy-vs-base comparison on the fixed eval (12 boards x 3 runs, board seed 100).

Each row: policy (one checkpoint, or several seeds pooled) against a base evaluated in the SAME batch (same yaml copy,
same boards). Columns: n, mean official score, correct-/wrong-port insertions, median final lateral offset, difference
policy - base with the paired-by-board 95% CI (cluster bootstrap over the 12 boards, 10,000 reps, as dsrl/paired.py),
the two-way CI (boards x seeds, both sides) when there are several seeds, the leave-one-board-out range of the
difference, the unpaired CI (runs within board, 2,000 reps per checkpoint), and how many seeds' means are above the base mean.

    .venv/bin/python reward_analysis/summary_methods.py      # writes results/summary_methods.csv / .md
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
REPS = 10_000

V4 = ["xvla-aic-v4"]
HIS15 = [f"dsrl-xvla-b1.5-s{i}" for i in range(6)]
REC = [f"dsrl-xvla-b1.5-rec-s{i}" for i in range(6)]
RETRAIN = [f"xvla-recap-v1-repro-s{i}-ckpt" for i in (1, 2, 3)]
B5 = [f"dsrl-xvla-b5-s{i}" for i in range(3)]
ENT = [f"dsrl-xvla-b1.5-rec-ent-s{i}" for i in range(3)]

# (method, batch csv stem, label, policy checkpoints, base checkpoints, base label)
ROWS = [
    ("Recap", "eval_s100", "Recap v1 (his checkpoint)", ["xvla-recap-v1"], V4, "v4"),
    ("Recap", "eval_s100", "Recap v2 (his checkpoint)", ["xvla-recap-v2"], V4, "v4"),
    ("Recap", "eval_s100", "Recap, original labels (control)", ["xvla-recap-v2labels-ckpt"], V4, "v4"),
    ("Recap", "eval_s100", "Recap, fixed labels", ["xvla-recap-fixed-ckpt"], V4, "v4"),
    ("Recap", "eval_s100", "Recap, fixed labels, round 2", ["xvla-recap-fixed-r2-ckpt"], V4, "v4"),
    ("Recap", "eval_s100", "Recap, fixed labels − control", ["xvla-recap-fixed-ckpt"], ["xvla-recap-v2labels-ckpt"],
     "control"),
    ("Reproduction", "eval_s100_n12_repro", "Recap v1 (his checkpoint)", ["xvla-recap-v1"], V4, "v4"),
    ("Reproduction", "eval_s100_n12_repro", "Recap v1 retrained, 3 seeds", RETRAIN, V4, "v4"),
    ("Reproduction", "eval_s100_n12_repro", "Recap v1 retrained − his checkpoint", RETRAIN, ["xvla-recap-v1"],
     "his Recap v1"),
    ("Reproduction", "eval_s100_n12_repro", "Residual SAC (Nov 12)", ["residual-xvla-nov12"], V4, "v4"),
    ("Reproduction", "eval_s100_n12_repro", "X-VLA + port estimate", ["xvla-port-v4"], V4, "v4"),
    ("DSRL", "eval_s100", "DSRL ±5, 3 seeds", B5, V4, "v4"),
    ("DSRL", "eval_s100", "DSRL ±1.5, Nov 15 agent (1st eval)", ["dsrl-xvla-b1.5-nov15"], V4, "v4"),
    ("DSRL", "eval_s100_n12_b15", "DSRL ±1.5, Nov 15 agent (re-run)", ["dsrl-xvla-b1.5-nov15"], V4, "v4"),
    ("DSRL", "eval_s100_n12_b15", "DSRL ±1.5, his reward, 6 seeds", HIS15, V4, "v4"),
    ("DSRL", "eval_s100_n12_rec", "DSRL ±1.5, his reward, 6 seeds (re-run)", HIS15, V4, "v4"),
    ("DSRL", "eval_s100_n12_rec", "DSRL ±1.5, recommended reward, 6 seeds", REC, V4, "v4"),
    ("DSRL", "eval_s100_n12_rec", "Recommended − his reward", REC, HIS15, "his-reward seeds"),
    # pre-registered 2026-11-21 (README.md, Pre-registrations): recommended reward + DSRL paper entropy setting
    ("DSRL", "eval_s100_n12_ent", "DSRL ±1.5, rec. reward, paper entropy, 3 seeds", ENT, V4, "v4"),
    ("DSRL", "eval_s100_n12_ent", "DSRL ±1.5, rec. reward, his entropy (re-run)", REC, V4, "v4"),
    ("DSRL", "eval_s100_n12_ent", "Paper entropy − his entropy (rec. reward)", ENT, REC, "rec. seeds, his entropy"),
    # backup: do the training rounds lost at startup explain the ±1.5 result?
    ("Lost rounds", "eval_s100_n12_b15", "±1.5 his reward, 2 full seeds (s3, s5)", [HIS15[3], HIS15[5]], V4, "v4"),
    ("Lost rounds", "eval_s100_n12_b15", "±1.5 his reward, 4 seeds that lost a round", [HIS15[i] for i in (0, 1, 2, 4)],
     V4, "v4"),
    ("Lost rounds", "eval_s100_n12_b15", "4 that lost a round − 2 full", [HIS15[i] for i in (0, 1, 2, 4)],
     [HIS15[3], HIS15[5]], "2 full seeds"),
    ("Lost rounds", "eval_s100_n12_rec", "±1.5 his reward, 2 full seeds (s3, s5), re-run", [HIS15[3], HIS15[5]], V4, "v4"),
    ("Lost rounds", "eval_s100_n12_rec", "±1.5 his reward, 4 that lost a round, re-run", [HIS15[i] for i in (0, 1, 2, 4)],
     V4, "v4"),
    ("Lost rounds", "eval_s100_n12_rec", "rec. reward, 4 full seeds (s0, s3, s4, s5)", [REC[i] for i in (0, 3, 4, 5)],
     V4, "v4"),
    ("Lost rounds", "eval_s100_n12_rec", "rec. reward, 2 that lost rounds (s1, s2)", [REC[1], REC[2]], V4, "v4"),
]


def board_means(d, cks, boards):
    out = []
    for c in cks:
        g = d[d.checkpoint == c]
        n = g.groupby("board").size()
        assert sorted(n.index) == boards and n.nunique() == 1, f"{c}: unbalanced or missing boards"
        out.append(g.groupby("board").official_score.mean().reindex(boards).to_numpy())
    return np.stack(out)


def row(method, stem, label, pol, base, blabel):
    d = pd.read_csv(R / f"{stem}_episodes.csv")
    boards = sorted(d[d.checkpoint.isin(base)].board.unique())
    bm, pm = board_means(d, base, boards), board_means(d, pol, boards)
    diff_b = pm.mean(0) - bm.mean(0)
    rng = np.random.default_rng(0)
    B = len(boards)
    idx = rng.integers(0, B, (REPS, B))
    paired = diff_b[idx].mean(1)
    two = (None, None)
    if len(pol) > 1 or len(base) > 1:
        si = rng.integers(0, len(pol), (REPS, len(pol)))
        bi = rng.integers(0, len(base), (REPS, len(base)))
        t = np.array([(pm[si[r]][:, idx[r]].mean(0) - bm[bi[r]][:, idx[r]].mean(0)).mean() for r in range(REPS)])
        two = tuple(np.percentile(t, [2.5, 97.5]))
    # unpaired: runs resampled within each board, each checkpoint independently (the earlier method)
    def within(c):
        arr = [d[(d.checkpoint == c) & (d.board == b)].official_score.to_numpy() for b in boards]
        return np.array([np.mean([rng.choice(x, len(x)).mean() for x in arr]) for _ in range(2000)])
    unp = np.mean([within(c) for c in pol], 0) - np.mean([within(c) for c in base], 0)
    lobo = [np.delete(diff_b, k).mean() for k in range(B)]
    p = d[d.checkpoint.isin(pol)]
    return {"method": method, "batch": stem, "policy": label, "base": blabel, "seeds": len(pol), "n": len(p),
            "n_base": int(d.checkpoint.isin(base).sum()), "mean": p.official_score.mean(),
            "base_mean": bm.mean(), "correct": int((p.inserted == "correct").sum()),
            "wrong": int((p.inserted == "wrong").sum()), "median_lateral_mm": p.lateral_mm.median(),
            "diff": diff_b.mean(), "paired_lo": np.percentile(paired, 2.5), "paired_hi": np.percentile(paired, 97.5),
            "twoway_lo": two[0], "twoway_hi": two[1],
            "unpaired_lo": np.percentile(unp, 2.5), "unpaired_hi": np.percentile(unp, 97.5), "lobo_min": min(lobo), "lobo_max": max(lobo),
            "boards_ahead": int((diff_b > 0).sum()),
            "seeds_above_base": int((pm.mean(1) > bm.mean()).sum()) if len(pol) > 1 else None,
            "seed_means": " ".join(f"{m:.1f}" for m in pm.mean(1)) if len(pol) > 1 else ""}


def main():
    have = lambda stem: (R / f"{stem}_episodes.csv").exists()
    for r in ROWS:
        if not have(r[1]):
            print(f"skip (no {r[1]}_episodes.csv yet): {r[2]}")
    t = pd.DataFrame([row(*r) for r in ROWS if have(r[1])])
    # base rows (v4 in each batch) for the test-retest view
    base = []
    for stem in ("eval_s100", "eval_s100_n12_b15", "eval_s100_n12_rec", "eval_s100_n12_repro", "eval_s100_n12_ent"):
        if not have(stem):
            continue
        d = pd.read_csv(R / f"{stem}_episodes.csv")
        for c in ("xvla-aic-v4", "xvla-recap-v1", "dsrl-xvla-b1.5-nov15", *HIS15, *REC):
            g = d[d.checkpoint == c]
            if len(g):
                base.append({"batch": stem, "checkpoint": c, "n": len(g), "mean": round(g.official_score.mean(), 2),
                             "correct": int((g.inserted == "correct").sum()), "wrong": int((g.inserted == "wrong").sum())})
    t.round(2).to_csv(R / "summary_methods.csv", index=False)
    pd.DataFrame(base).to_csv(R / "summary_retest.csv", index=False)
    show = t.assign(**{"diff [paired CI]": t.apply(lambda r: f"{r['diff']:+.1f} [{r.paired_lo:.1f}, {r.paired_hi:.1f}]", 1),
                       "two-way CI": t.apply(lambda r: "" if pd.isna(r.twoway_lo) else f"[{r.twoway_lo:.1f}, {r.twoway_hi:.1f}]", 1),
                       "unpaired CI": t.apply(lambda r: f"[{r.unpaired_lo:.1f}, {r.unpaired_hi:.1f}]", 1),
                       "drop one board": t.apply(lambda r: f"{r.lobo_min:+.1f} to {r.lobo_max:+.1f}", 1)})
    cols = ["method", "batch", "policy", "base", "n", "mean", "base_mean", "correct", "wrong", "median_lateral_mm",
            "diff [paired CI]", "two-way CI", "unpaired CI", "drop one board", "boards_ahead", "seeds_above_base", "seed_means"]
    (R / "summary_methods.md").write_text(show[cols].round(1).to_markdown(index=False) + "\n\nTest-retest (same boards, "
        "separate batches):\n\n" + pd.DataFrame(base).to_markdown(index=False) + "\n")
    print(show[cols].round(1).to_string(index=False))
    print(pd.DataFrame(base).to_string(index=False))


if __name__ == "__main__":
    main()
