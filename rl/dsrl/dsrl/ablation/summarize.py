#!/usr/bin/env python3
"""Summarise the SAC ablation (pre-registered, README.md, Pre-registrations 2026-11-21): per-run blow-up flags, per-variant counts
and the pre-registered verdicts, and the L8 figure.

Blow-up (per run, at episode 300): α ≥ 10 (mean of the last 20 episodes) or mean |min Q(s, a~π)| ≥ 1e5 (last
diagnostic). Figure: x = environment steps; per variant, mean ± 1 SD across its seeds of log10 α and log10 |Q|
(SD of the log, a spread, not a CI); each seed held at its last value on a common step grid, drawn only up to the
shortest seed of that variant.

    .venv/bin/python dsrl/ablation/summarize.py     # → dsrl/ablation/results/summary.csv, summary.md, ablation_l8.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
NAMES = {"a": "a  his setting (H̄ −600, α·log π in y)", "b": "b  paper setting (H̄ −300, no α·log π in y)",
         "c": "c  a, no α·log π in y", "d": "d  a, H̄ −300", "e": "e  a, fixed α 0.1",
         "f1": "f1 a, time-out = terminal", "f2": "f2 a, τ halved"}
COL = dict(zip(NAMES, ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#eda100", "#008300", "#6250d6"]))
CLAIM = {"c": "α·log π in the critic target is necessary for the blow-up", "d": "the −600 target is necessary",
         "e": "α auto-tuning is necessary", "b": "the paper setting prevents it",
         "f1": "time-out bootstrapping is necessary", "f2": "target-network speed is necessary"}


def main():
    runs = {p.stem: pd.read_csv(p) for p in sorted(R.glob("*_s*.csv"))}
    rows = []
    for k, d in runs.items():
        v, s = k.rsplit("_s", 1)
        fin = d.iloc[-1]
        diag = d.dropna(subset=["q_abs"]).iloc[-1]
        a20 = d.alpha.tail(20).mean()
        rows.append({"variant": v, "seed": int(s), "episodes": int(fin.episode), "complete": fin.episode == 300,
                     "env_steps": int(fin.env_steps), "alpha_last20": a20, "entropy_last20": d.entropy.tail(20).mean(),
                     "sat_last20": d.sat_frac.tail(20).mean(), "q_abs": diag.q_abs, "q_mean": diag.q_mean,
                     "q_fixed_point": diag.q_fixed_point, "return_last20": d["return"].tail(20).mean(),
                     "blowup": bool(a20 >= 10 or diag.q_abs >= 1e5)})
    t = pd.DataFrame(rows).sort_values(["variant", "seed"])
    t.round(4).to_csv(R / "summary.csv", index=False)
    c = t[t.complete]
    agg = c.groupby("variant").agg(seeds=("seed", "count"), blowups=("blowup", "sum"),
                                   alpha_med=("alpha_last20", "median"), q_abs_med=("q_abs", "median"),
                                   fixed_point_med=("q_fixed_point", "median"), sat_med=("sat_last20", "median"),
                                   entropy_med=("entropy_last20", "median"), return_med=("return_last20", "median"))
    agg = agg.reindex([v for v in NAMES if v in agg.index])
    lines = ["| variant | seeds | blow-ups | median α (last 20) | median \\|Q\\| | median fixed point | median sat. | median entropy | median return |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v, r in agg.iterrows():
        lines.append(f"| {NAMES[v]} | {r.seeds} | {int(r.blowups)}/{r.seeds} | {r.alpha_med:.3g} | {r.q_abs_med:.3g} | "
                     f"{r.fixed_point_med:.3g} | {100 * r.sat_med:.1f}% | {r.entropy_med:.0f} | {r.return_med:.1f} |")
    verdict = []
    if "a" in agg.index and agg.loc["a", "seeds"] == 10:
        valid = agg.loc["a", "blowups"] >= 8
        verdict.append(f"(0) a blows up in {int(agg.loc['a', 'blowups'])}/10 → toy "
                       + ("reproduces the blow-up" if valid else "does NOT reproduce it: all claims inconclusive"))
        if valid:
            for v, claim in CLAIM.items():
                if v in agg.index and agg.loc[v, "seeds"] == 10:
                    none = 10 - int(agg.loc[v, "blowups"])
                    verdict.append(f"{v}: no blow-up in {none}/10 → " + (f"\"{claim}\"" if none >= 8 else f"not shown ({claim})"))
                elif v in agg.index:
                    verdict.append(f"{v}: only {agg.loc[v, 'seeds']}/10 seeds complete → no verdict")
            if not any(v in agg.index and agg.loc[v, "seeds"] == 10 and 10 - agg.loc[v, "blowups"] >= 8 for v in "cde"):
                verdict.append("none of c, d, e qualifies → \"no single cause among these\"")
    else:
        verdict.append("a incomplete → no verdict yet")
    (R / "summary.md").write_text("\n".join(lines) + "\n\nPre-registered verdicts:\n\n" + "\n".join(f"- {x}" for x in verdict) + "\n")
    print("\n".join(lines)); print("\n".join(verdict))

    plot(runs, R / "ablation_l8.png", 1.0)
    plot(runs, R / "ablation_l8_slide.png", 1.45)  # same figure, larger text, no suptitle (caption on the slide)


def plot(runs, out, k):
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=150)
    for ax, (col, lab) in zip(axs, [("alpha", "α (entropy temperature)"), ("q_abs", "mean |Q(s, a~π)|")]):
        for v in NAMES:
            ds = [d for k, d in runs.items() if k.rsplit("_s", 1)[0] == v]
            if not ds:
                continue
            ds = [d.dropna(subset=[col]) for d in ds]
            end = min(d.env_steps.iloc[-1] for d in ds)
            start = max(d.env_steps.iloc[0] for d in ds)
            grid = np.linspace(start, end, 200)
            M = np.stack([np.log10(np.maximum(d[col].to_numpy(), 1e-6))[np.searchsorted(d.env_steps.to_numpy(), grid, "right") - 1] for d in ds])
            m = M.mean(0)
            ax.plot(grid, 10 ** m, color=COL[v], lw=2, label=f"{NAMES[v]} (n = {len(ds)})")
            if len(ds) > 1:
                sd = M.std(0, ddof=1)
                ax.fill_between(grid, 10 ** (m - sd), 10 ** (m + sd), color=COL[v], alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.axhline(10 if col == "alpha" else 1e5, color="#14213D", lw=1, ls="--")
        ax.set_title(lab + (("  (dashed: blow-up threshold 10)" if col == "alpha" else "  (dashed: blow-up threshold 1e5)") if k == 1 else ("  (dashed: 10)" if col == "alpha" else "  (dashed: 1e5)")),
                     loc="left", fontsize=11 * k)
        ax.set_xlabel("environment steps (chunks)", fontsize=11 * k)
        ax.tick_params(labelsize=10 * k)
        ax.grid(color="#E4E1D8", lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].legend(frameon=False, fontsize=9 * k if k == 1 else 8.5 * k, loc="upper left")
    if k == 1:
        fig.suptitle("SAC ablation on a 600-dim toy DSRL task (his ResidualSAC): line = mean of log10 across seeds, band = ±1 sd "
                 "of log10 across seeds (not a CI)", x=0.01, ha="left", fontsize=10.5, color="#5B6472")
    fig.tight_layout(rect=(0, 0, 1, 0.95 if k == 1 else 1))
    fig.savefig(out)


if __name__ == "__main__":
    main()
