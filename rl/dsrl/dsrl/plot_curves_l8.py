#!/usr/bin/env python3
"""DSRL ±1.5 learning curves in the course's reporting format (EEE598 L8), one panel per reward.

x = environment steps = RL steps = 1 s action chunks, cumulative per seed (from each episode's "steps").
y = rolling mean of the episodic return over the last 20 episodes, per seed (the training reward of that panel:
    returns of the two rewards are on different scales and are not compared across panels).
Line = mean across the 6 seeds; band = ±1 sample SD across seeds (ddof = 1), NOT a confidence interval.
Each seed's curve is evaluated on a common step grid by holding its last value (no interpolation); the mean and
band are drawn only where every seed has data (from the step at which all seeds have 20 episodes to the shortest
seed's total); × marks where each seed stops. Seeds = independent processes (agent unseeded), board seeds
30500-30514 for all. Lost rounds (no ground-truth TF at startup) are simply absent from a seed's log.

    .venv/bin/python dsrl/plot_curves_l8.py     # → reward_analysis/results/dsrl_b1.5_curves_l8.png / .csv
"""
import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))

AIC = AIC_ROOT / "outputs/rl"
OUT = Path(__file__).resolve().parents[1] / "reward_analysis/results"
W = 20
INK, MUTED, GRID = "#14213D", "#5B6472", "#E4E1D8"
PANELS = [("his reward (100·Δd + 50 on insertion − penalties)", "dsrl_b1.5_s{}", "#2a78d6"),
          ("recommended reward (scorer potentials, REPORT.md §4)", "dsrl_b1.5_rec_s{}", "#eb6834")]


def seed_curve(run):
    L = [json.loads(x) for x in (AIC / run / "agent/episodes.jsonl").read_text().splitlines() if x.strip()]
    steps = np.cumsum([e["steps"] for e in L])
    ret = pd.Series([e["return"] for e in L]).rolling(W, min_periods=W).mean().to_numpy()
    return steps, ret, len(L)


def main():
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=160)
    rows = []
    for ax, (title, pat, col) in zip(axs, PANELS):
        curves = [seed_curve(pat.format(i)) for i in range(6)]
        start = max(s[W - 1] for s, _, _ in curves)
        end = min(s[-1] for s, _, _ in curves)
        grid = np.arange(start, end + 1, 50)
        M = np.stack([r[np.searchsorted(s, grid, side="right") - 1] for s, r, _ in curves])
        for i, (s, r, n) in enumerate(curves):
            ax.plot(s, r, color=col, alpha=0.28, lw=1)
            ax.scatter([s[-1]], [r[-1]], marker="x", color=col, s=40, lw=1.6, zorder=4)
        mean, sd = M.mean(0), M.std(0, ddof=1)
        ax.fill_between(grid, mean - sd, mean + sd, color=col, alpha=0.18, lw=0, label="±1 sd across seeds (not a CI)")
        ax.plot(grid, mean, color=col, lw=2.4, label="mean of 6 seeds")
        ax.set_title(f"DSRL ±1.5, {title}", loc="left", fontsize=11.5, color=INK)
        ax.set_xlabel("environment steps (1 s action chunks, cumulative per seed)", fontsize=11, color=INK)
        ax.set_ylabel(f"episodic return, rolling mean of {W} episodes", fontsize=11, color=INK)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.legend(frameon=False, fontsize=10, loc="lower left")
        ax.text(0.99, 0.02, f"episodes per seed: {', '.join(str(n) for *_, n in curves)}\n× = where each seed stops",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color=MUTED)
        for g, m, d in zip(grid, mean, sd):
            rows.append({"panel": pat.split("_s")[0], "env_steps": int(g), "mean": m, "sd": d})
    fig.suptitle("Learning curves, 6 independent seeds per reward; returns are not comparable across panels; "
                 "mean and band only where all 6 seeds have data", x=0.01, ha="left", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "dsrl_b1.5_curves_l8.png")
    pd.DataFrame(rows).round(4).to_csv(OUT / "dsrl_b1.5_curves_l8.csv", index=False)
    print("ok", {p: len([r for r in rows if r["panel"] == p]) for p in {r["panel"] for r in rows}})


if __name__ == "__main__":
    main()
