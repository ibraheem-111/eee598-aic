#!/usr/bin/env python3
"""Fixed-board eval results: one row per episode, one table per checkpoint, lateral-offset and reward plots.

Reads eval/run_eval.sh outputs: episodes in RUNS/<config>/<ckpt>_r<k>/ (rl_steps.json, data.npz, meta.json,
manifest.json) and the engine's scoring.yaml in $AIC_ROOT/outputs/rl/eval_<config>_<ckpt>_r<k>/round_000_s100/.
Only jobs that pass eval/check_job.py are used. Trials are matched to episodes by time order and checked against
the task in meta.json.

Per checkpoint (n = valid episodes; 12 boards x repeats): correct-port and wrong-port insertion rate, partial
insertion, mean official score, median final lateral / axial plug-port offset, and the three returns (current,
scorer-mirrored, recommended). 95% CIs: percentile bootstrap resampling runs within each board, 10,000 reps.

    .venv/bin/python reward_analysis/eval_table.py --runs $RUNS_DIR/eval_s100_n12
Writes results/eval_s100_episodes.csv, eval_s100_table.csv/.md, eval_s100_lateral.png, eval_s100_rewards.png.
"""

import os
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reward_features import episode_features, geometry, insertion_kind, load_episode  # noqa: E402
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))

OUT = HERE / "results"
AIC = AIC_ROOT
# Fixed checkpoint -> colour (reference palette slots 1-7, in order; never re-assigned when a series is missing).
# The DSRL ±5 and ±1.5 seeds share one neutral grey: they are one method, and each panel names its seed.
DSRL = (["dsrl-xvla-b1.5-nov15"] + [f"dsrl-xvla-b5-s{i}" for i in range(3)]
        + [f"dsrl-xvla-b1.5-s{i}" for i in range(6)] + [f"dsrl-xvla-b1.5-rec-s{i}" for i in range(6)]
        + [f"xvla-recap-v1-repro-s{i}-ckpt" for i in (1, 2, 3)] + ["residual-xvla-nov12", "xvla-port-v4"]
        + [f"dsrl-xvla-b1.5-rec-ent-s{i}" for i in range(3)])
ORDER = ["xvla-aic-v4", "xvla-recap-v1", "xvla-recap-v2", "xvla-recap-v2labels-ckpt", "xvla-recap-fixed-ckpt",
         "xvla-recap-fixed-r2-ckpt"] + DSRL
COLOR = dict(zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#eda100", "#008300", "#6250d6"] + ["#8a8984"] * 23))
LABEL = {"xvla-aic-v4": "X-VLA BC (v4)", "xvla-recap-v1": "Recap v1", "xvla-recap-v2": "Recap v2",
         "xvla-recap-v2labels-ckpt": "Recap, v2 labels (control)", "xvla-recap-fixed-ckpt": "Recap, fixed labels",
         "xvla-recap-fixed-r2-ckpt": "Recap, fixed labels, round 2", "dsrl-xvla-b1.5-nov15": "DSRL ±1.5 (Nov 15 agent)",
         **{f"dsrl-xvla-b5-s{i}": f"DSRL ±5, seed {i}" for i in range(3)},
         **{f"dsrl-xvla-b1.5-s{i}": f"DSRL ±1.5, seed {i}" for i in range(6)},
         **{f"dsrl-xvla-b1.5-rec-s{i}": f"DSRL ±1.5 rec. reward, seed {i}" for i in range(6)},
         **{f"xvla-recap-v1-repro-s{i}-ckpt": f"Recap v1 retrained, seed {i}" for i in (1, 2, 3)},
         "residual-xvla-nov12": "Residual SAC (Nov 12)", "xvla-port-v4": "X-VLA + port estimate",
         **{f"dsrl-xvla-b1.5-rec-ent-s{i}": f"DSRL ±1.5 rec. reward, paper entropy, seed {i}" for i in range(3)}}


def load(runs):
    cname = runs.name
    rows = []
    for job in sorted(p for p in runs.iterdir() if p.is_dir() and (p / "manifest.json").exists()):
        man = json.loads((job / "manifest.json").read_text())
        ck, k = man["checkpoint"], man["repeat"]
        rnd = AIC / "outputs/rl" / f"eval_{cname}_{ck}_r{k}" / "round_000_s100"
        chk = subprocess.run([sys.executable, str(HERE.parent / "eval/check_job.py"), str(rnd), str(job),
                              str(man["boards"])], capture_output=True, text=True)
        if chk.returncode:
            print(f"skip {job.name}: {chk.stdout.strip()}")
            continue
        y = yaml.safe_load((rnd / "scoring.yaml").read_text())
        cfg = yaml.safe_load(Path(man["config"]).read_text())["trials"]
        trials = sorted((t for t in y if t.startswith("trial_")), key=lambda t: int(t.split("_")[1]))
        eps = sorted(p.parent for p in job.glob("*/rl_steps.json"))
        for t, ep in zip(trials, eps):
            e = load_episode(ep)
            task = e["meta"]["task"]
            want = cfg[t]["tasks"]["task_1"]
            assert (task["target_module_name"], task["port_name"]) == (want["target_module_name"], want["port_name"]), \
                f"{job.name} {t}: episode {ep.name} is for {task['port_name']} on {task['target_module_name']}"
            _, f = episode_features(e)
            d, lat, ax, _, _ = geometry(e["steps"][-1]["priv"])
            off = y[t]
            t3 = float(off["tier_3"]["score"])
            rows.append({"checkpoint": ck, "repeat": k, "board": int(t.split("_")[1]), "port_type": task["port_type"],
                         "episode": ep.name, "inserted": insertion_kind(e["meta"]) or "none",
                         "partial": 38.0 <= t3 <= 50.0, "official_score": sum(float(off[x]["score"]) for x in ("tier_1", "tier_2", "tier_3")),
                         "official_tier3": t3, "official_contacts": float(off["tier_2"]["categories"]["contacts"]["score"]),
                         "d0_cm": 100 * f["d0"], "d_final_cm": 100 * d, "lateral_mm": 1000 * lat, "axial_mm": 1000 * ax,
                         "return_current": f["return_ibraheem"], "return_scorer": f["return_scorer"],
                         "return_recommended": f["return_recommended"], "replica_score": f["score_replica"]})
    return pd.DataFrame(rows)


def boot(df, stat, reps=10000, seed=0):
    """Percentile CI, resampling repeats within each board (stratified)."""
    rng = np.random.default_rng(seed)
    groups = [g["v"].to_numpy() for _, g in df.groupby("board")]
    vals = np.empty(reps)
    for r in range(reps):
        vals[r] = stat(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]))
    return np.percentile(vals, [2.5, 97.5])


def table(df):
    out = []
    for ck in [c for c in ORDER if c in set(df.checkpoint)] + sorted(set(df.checkpoint) - set(ORDER)):
        g = df[df.checkpoint == ck]
        row = {"checkpoint": LABEL.get(ck, ck), "n": len(g), "boards": g.board.nunique(), "repeats": g.repeat.nunique()}
        for name, col, stat, fmt in [
            ("correct-port %", "inserted", lambda x: 100 * np.mean(x == "correct"), "{:.1f}"),
            ("wrong-port %", "inserted", lambda x: 100 * np.mean(x == "wrong"), "{:.1f}"),
            ("partial %", "partial", lambda x: 100 * np.mean(x), "{:.1f}"),
            ("mean score", "official_score", np.mean, "{:.1f}"),
            ("median lateral mm", "lateral_mm", np.median, "{:.1f}"),
            ("median axial mm", "axial_mm", np.median, "{:.1f}")]:
            sub = g[["board", col]].rename(columns={col: "v"})
            v = stat(sub.v.to_numpy())
            lo, hi = boot(sub, stat)
            row[name] = fmt.format(v)
            row[name + " CI"] = f"[{fmt.format(lo)}, {fmt.format(hi)}]"
        row["insertions (correct/wrong)"] = f"{int((g.inserted == 'correct').sum())}/{int((g.inserted == 'wrong').sum())}"
        row["mean return current / recommended"] = f"{g.return_current.mean():.1f} / {g.return_recommended.mean():.1f}"
        out.append(row)
    return pd.DataFrame(out)


def plots(df, stem="eval_s100"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    cks = [c for c in ORDER if c in set(df.checkpoint)]
    # 1) final lateral offset, one panel per checkpoint (shared axes)
    fig, axs = plt.subplots(len(cks), 1, figsize=(7, 1.6 * len(cks) + 0.8), sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    bins = np.arange(0, 62, 2.5)
    for ax, ck in zip(axs, cks):
        g = df[df.checkpoint == ck]
        ax.hist(np.clip(g.lateral_mm, 0, 60), bins=bins, color=COLOR[ck], edgecolor="#fcfcfb", linewidth=2)
        m = g.lateral_mm.median(); x = min(m, 60)   # a median beyond the axis is drawn at 60 and says so
        ax.axvline(x, color="#0b0b0b", lw=1.5)
        left = x > 40   # keep the label off the tall ">60" bar
        ax.text(x - 0.8 if left else x + 0.8, ax.get_ylim()[1] * 0.8,
                f"median {m:.1f} mm" + (" (off scale)" if m > 60 else ""), fontsize=9,
                color="#0b0b0b", ha="right" if left else "left")
        ax.set_title(f"{LABEL[ck]}  (n = {len(g)})", loc="left", fontsize=10, color="#0b0b0b")
        for x, lab in ((5, "5 mm entrance tolerance"), (23, "23 mm port spacing")):
            ax.axvline(x, color="#52514e", lw=1, ls=(0, (4, 3)))
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    axs[-1].set_xlabel("final lateral offset, plug to target port (mm, base x/y, last chunk; >60 shown at 60)")
    for ax in axs:
        ax.set_ylabel("episodes")
    fig.suptitle("Where each checkpoint ends: lateral offset to the target port (12 boards, seed 100)\n"
                 "dashed: 5 mm scorer entrance tolerance, 23 mm SFP port spacing; solid: median", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}_lateral.png", dpi=160)
    plt.close(fig)
    # 2) current vs recommended return against the official score, same episodes (BC and Recap checkpoints only:
    # the reward comparison is about Recap's labels; DSRL episodes are left out so the figure doesn't change with them)
    from scipy.stats import spearmanr
    df = df[~df.checkpoint.isin(DSRL)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for ax, col, name in ((axs[0], "return_current", "original reward (100·Δd + 50 any insertion)"),
                          (axs[1], "return_recommended", "recommended reward (scorer potential + alignment)")):
        for kind, mk, sz in (("none", "o", 18), ("wrong", "X", 70), ("correct", "*", 140)):
            g = df[df.inserted == kind]
            ax.scatter(g.official_score, g[col], s=sz, marker=mk, color="#2a78d6" if kind == "none" else
                       ("#e34948" if kind == "wrong" else "#008300"), edgecolor="#fcfcfb", linewidth=0.8,
                       label={"none": "no insertion", "wrong": "wrong-port insertion", "correct": "correct-port insertion"}[kind])
        rho = spearmanr(df.official_score, df[col]).statistic
        ax.set_title(f"{name}\nSpearman with official score: {rho:.2f}", loc="left", fontsize=10)
        ax.set_xlabel("official score per episode (scoring.yaml)")
        ax.set_ylabel("episode return")
        ax.grid(color="#e6e5e0", lw=0.8)
    axs[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(f"Same {len(df)} eval episodes, two rewards", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}_rewards.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    a = ap.parse_args()
    df = load(a.runs)
    stem = "eval_s100" if a.runs.name == "eval_s100_n12" else a.runs.name
    df.to_csv(OUT / f"{stem}_episodes.csv", index=False)
    tb = table(df)
    tb.to_csv(OUT / f"{stem}_table.csv", index=False)
    show = tb[["checkpoint", "correct-port %", "wrong-port %", "mean score", "mean score CI", "median lateral mm",
               "median lateral mm CI", "n"]]
    (OUT / f"{stem}_table.md").write_text(show.to_markdown(index=False) + "\n\n95% CIs: bootstrap over runs within "
                                          "each board (10,000 reps). n = episodes (12 boards x repeats).\n")
    print(show.to_string(index=False))
    plots(df, stem)


if __name__ == "__main__":
    main()
