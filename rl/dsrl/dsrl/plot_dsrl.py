#!/usr/bin/env python3
"""DSRL training curves: ±5 seeds (outputs/rl/dsrl_b5_s<i>/agent/episodes.jsonl) vs Ibraheem's Nov 15 ±1.5 run.

x = training episode (1 episode = one board, ~55 one-second chunks = ~55 SAC env steps; 60 s limit).
Per seed: rolling mean over 20 episodes of the episode return (Ibraheem's reward) and of the final plug-port
distance. Across seeds: mean, band = ±1 sample std (ddof=1; NOT a confidence interval), drawn only up to the
shortest seed (common budget); each seed's last episode is marked. The Nov 15 run (1 seed, different boards:
seeds 500-514) is a reference line, not a paired comparison.
    .venv/bin/python dsrl/plot_dsrl.py [--bound 5]
Writes reward_analysis/results/dsrl_b<bound>_curves.png and dsrl_b<bound>_curves.csv.
"""
import os
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))
AIC_DATA = Path(os.environ.get("AIC_DATA", AIC_ROOT / "data"))

AIC = AIC_ROOT
OUT = Path(__file__).resolve().parents[1] / "reward_analysis/results"
NOV15 = AIC_DATA / "rl_agents/dsrl_xvla/episodes.jsonl"
W = 20


def load(f):
    d = pd.DataFrame([json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()])
    d["d_final_cm"] = 100 * d.d_final
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bound", default="5")
    a = ap.parse_args()
    runs = sorted((AIC / "outputs/rl").glob(f"dsrl_b{a.bound}_s*/agent/episodes.jsonl"))
    seeds = {f.parts[-3].split("_")[-1]: load(f) for f in runs}
    ref = load(NOV15)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    C5, CREF = "#2a78d6", "#eb6834"
    common = min(len(d) for d in seeds.values())
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = []
    for ax, col, name in ((axs[0], "return", "episode return (Ibraheem's reward)"),
                          (axs[1], "d_final_cm", "final plug-port distance (cm)")):
        roll = {s: d[col].rolling(W, min_periods=W).mean().to_numpy() for s, d in seeds.items()}
        for s, r in roll.items():
            x = np.arange(1, len(r) + 1)
            ax.plot(x, r, color=C5, lw=0.8, alpha=0.45)
            ax.plot(x[-1], r[-1], marker="x", color=C5, ms=7, mew=1.5)
            for e, v in enumerate(r):
                rows.append({"run": f"b{a.bound}_{s}", "metric": col, "episode": e + 1, "rolling": v})
        M = np.vstack([r[:common] for r in roll.values()])
        x = np.arange(1, common + 1)
        mean = M.mean(0)
        ax.plot(x, mean, color=C5, lw=2, label=f"±{a.bound}: mean of {len(seeds)} seeds")
        if len(seeds) > 1:
            sd = M.std(0, ddof=1)
            ax.fill_between(x, mean - sd, mean + sd, color=C5, alpha=0.15, lw=0, label="±1 sample std (not a CI)")
        rr = ref[col].rolling(W, min_periods=W).mean().to_numpy()
        ax.plot(np.arange(1, len(rr) + 1), rr, color=CREF, lw=2, label="±1.5, Nov 15 (1 seed, other boards)")
        for e, v in enumerate(rr):
            rows.append({"run": "b1.5_nov15", "metric": col, "episode": e + 1, "rolling": v})
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel("training episode (≈55 SAC steps each)")
        ax.grid(color="#e6e5e0", lw=0.8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3)
    fig.suptitle(f"DSRL on X-VLA (frozen v4) during training, noise bound ±{a.bound} vs the Nov 15 ±1.5 run: rolling mean over {W} episodes\n"
                 f"thin = each seed, x = where it stopped; mean and band only up to the shortest seed ({common} episodes)",
                 x=0.02, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / f"dsrl_b{a.bound}_curves.png", dpi=160)
    pd.DataFrame(rows).to_csv(OUT / f"dsrl_b{a.bound}_curves.csv", index=False)
    for s, d in seeds.items():
        print(f"{s}: {len(d)} episodes, insertions {int(d.inserted.sum())}, last-{W} return {d['return'].tail(W).mean():.1f}, "
              f"first-{W} {d['return'].head(W).mean():.1f}")
    print(f"nov15: {len(ref)} episodes, insertions {int(ref.inserted.sum())}, last-{W} {ref['return'].tail(W).mean():.1f}, "
          f"first-{W} {ref['return'].head(W).mean():.1f}")


if __name__ == "__main__":
    main()
