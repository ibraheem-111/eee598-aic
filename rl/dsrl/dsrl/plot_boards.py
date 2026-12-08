#!/usr/bin/env python3
"""Per-board view of a paired comparison (what dsrl/paired.py resamples): for each eval board, the policy's mean
official score minus the base's mean on that board (solid dot), each policy run minus the base mean (faint dots,
correct-port insertions ringed), and the overall difference with its paired-by-board 95% CI (band).

    .venv/bin/python dsrl/plot_boards.py --episodes <..._episodes.csv> --base xvla-aic-v4 --policy <ckpt>... \
        --label "Nov 15 DSRL ±1.5 − base" --out reward_analysis/results/<name>.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID, BLUE, ORANGE = "#14213D", "#5B6472", "#D9D6CC", "#2a78d6", "#eb6834"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.episodes)
    base, pol = d[d.checkpoint.isin(a.base)], d[d.checkpoint.isin(a.policy)]
    boards = sorted(base.board.unique())
    bmean = base.groupby("board").official_score.mean().reindex(boards)
    pmean = pol.groupby("board").official_score.mean().reindex(boards)
    diff = (pmean - bmean).to_numpy()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(boards), (10_000, len(boards)))
    lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
    ptype = base.groupby("board").port_type.first().reindex(boards)

    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=150)
    y = np.arange(len(boards))[::-1]
    ax.axvspan(lo, hi, color=BLUE, alpha=0.12, lw=0)
    ax.axvline(diff.mean(), color=BLUE, lw=2)
    ax.axvline(0, color=INK, lw=1.2)
    for yi, b in zip(y, boards):
        g = pol[pol.board == b]
        x = g.official_score.to_numpy() - bmean[b]
        ax.scatter(x, np.full(len(x), yi), s=40, color=BLUE, alpha=0.35, lw=0, zorder=2)
        ins = g.inserted.to_numpy() == "correct"
        ax.scatter(x[ins], np.full(ins.sum(), yi), s=170, facecolors="none", edgecolors=ORANGE, lw=2.2, zorder=4)
    ax.scatter(diff, y, s=110, color=BLUE, zorder=3, edgecolors="white", lw=1.5)
    ax.set_yticks(y, [f"board {b}  {ptype[b].upper()}" for b in boards], fontsize=12, color=INK)
    ax.set_xlabel(f"{a.label}: official score per episode (points)", fontsize=13, color=INK)
    ax.tick_params(axis="x", labelsize=12, colors=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.text(hi, len(boards) - 0.35, f"  mean {diff.mean():+.1f}, paired 95% CI [{lo:.1f}, {hi:.1f}]",
            color=BLUE, fontsize=12.5, va="bottom")
    ax.set_ylim(-0.7, len(boards) - 0.1)
    n_b, n_p = len(base), len(pol)
    fig.text(0.01, 0.01, f"Solid dot: board mean difference; faint dots: each policy run minus the base mean on that "
             f"board; ringed: correct-port insertion. n = {n_p} policy / {n_b} base episodes, {len(boards)} boards.",
             fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(a.out)
    print(f"{a.out}: mean {diff.mean():+.2f} [{lo:.2f}, {hi:.2f}], ahead on {(diff > 0).sum()}/{len(boards)} boards")


if __name__ == "__main__":
    main()
