#!/usr/bin/env python3
"""Plot the DSRL noise sweep (noise_sweep.py outputs): executed-chunk spread vs noise scale, per checkpoint.

    .venv/bin/python noise_sweep/plot_noise.py reward_analysis/results/noise_sweep_xvla-aic-v4_frames.csv [more ...]
Writes reward_analysis/results/noise_sweep.png. Line = median over frames, band = 10th-90th percentile over frames
(spread of the per-frame spread, not a confidence interval).
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__import__("os").environ.get("NOISE_PLOT_OUT", Path(__file__).resolve().parents[1] / "reward_analysis/results/noise_sweep.png"))
COLOR = {"xvla-aic-v4": "#2a78d6", "xvla-recap-v1": "#eb6834"}
LABEL = {"xvla-aic-v4": "X-VLA BC (v4)", "xvla-recap-v1": "Recap v1"}
PORT_SPACING, SFP_DEPTH = 23.0, 45.8   # mm


def main(paths):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#52514e"})
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5), sharey="row")
    n_frames = {}
    for p in paths:
        ck = Path(p).stem.replace("noise_sweep_", "").replace("_frames", "")
        df = pd.read_csv(p)
        n_frames[ck] = df.frame.nunique()
        for j, kind in enumerate(("gauss", "box")):
            for i, (col, name) in enumerate((("lateral_range_mm", "lateral (x/y)"), ("axial_sd_mm", "axial (z)"))):
                ax = axs[i, j]
                g = df[(df.kind == kind) & (df.scale > 0)].groupby("scale")[col]
                x = np.array(sorted(g.groups))
                med, lo, hi = g.median().loc[x], g.quantile(0.1).loc[x], g.quantile(0.9).loc[x]
                ax.fill_between(x, lo, hi, color=COLOR.get(ck, "#6250d6"), alpha=0.18, linewidth=0)
                ax.plot(x, med, color=COLOR.get(ck, "#6250d6"), lw=2, marker="o", ms=6,
                        label=f"{LABEL.get(ck, ck)} ({n_frames[ck]} frames)")
    for i, (name, unit) in enumerate((("lateral range across 32 samples", "mm"), ("axial std across 32 samples", "mm"))):
        for j, kind in enumerate(("Gaussian: noise = s · N(0,1)", "DSRL box: noise ~ U[-b, b]")):
            ax = axs[i, j]
            ax.set_yscale("log")
            ax.axhline(PORT_SPACING, color="#52514e", lw=1, ls=(0, (4, 3)))
            ax.text(ax.get_xlim()[0] if False else 0.02, PORT_SPACING * 1.08, "23 mm SFP port spacing",
                    transform=ax.get_yaxis_transform(), fontsize=8, color="#52514e")
            ax.axhline(SFP_DEPTH, color="#52514e", lw=1, ls=(0, (1, 2)))
            ax.text(0.02, SFP_DEPTH * 1.08, "45.8 mm SFP entrance depth", transform=ax.get_yaxis_transform(),
                    fontsize=8, color="#52514e")
            ax.grid(color="#e6e5e0", lw=0.8, which="major", axis="y")
            ax.set_title(f"{kind}\n{name}", loc="left", fontsize=10)
            ax.set_xlabel("noise scale s (s = 1: X-VLA's ordinary sampling)" if j == 0 else "noise bound b (Nov 15 DSRL run: 1.5)")
            if j == 0:
                ax.set_ylabel(f"executed 1 s displacement, {unit}")
    axs[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("How far can the flow noise move X-VLA's executed chunk? (median over demo frames, band = 10th-90th pct)",
                 x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT, dpi=160)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
