#!/usr/bin/env python3
"""Evaluate the scorer-mirrored reward (reward_features.py) and the reward used by RunResidualRL/DSRL/Recap
on logged data. Writes CSV + PNG to reward_analysis/results/.

    python reward_analysis/evaluate_reward.py --rollouts <dir with rl_steps.json episodes> \
        --agents <aic-rl-agents dir> --demos <aic-cheatcode-v4 dir>
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from reward_features import FORCE_LIMIT, episode_features, load_episode  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8986"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def auc(y, s):
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def load_rollouts(root):
    E, R = [], []
    for p in sorted(Path(root).rglob("rl_steps.json")):
        try:
            rows, e = episode_features(load_episode(p.parent))
        except Exception as ex:  # noqa: BLE001
            print("skip", p.parent, ex)
            continue
        e["source"] = p.parent.relative_to(root).parts[0]
        for r in rows:
            r["ep"] = len(E)
        E.append(e)
        R += rows
    return pd.DataFrame(E), pd.DataFrame(R)


def demo_features(root):
    """CheatCode demos (all inserted): proxy distance = |tcp - final tcp|, force over limit, near-port profile."""
    d = pd.read_parquet(Path(root) / "data/chunk-000/file-000.parquet", columns=["observation.state", "timestamp",
                                                                                 "episode_index"])
    rows, near = [], []
    for e, g in d.groupby("episode_index"):
        s = np.stack(g["observation.state"].to_numpy())
        t = g["timestamp"].to_numpy()
        p, f = s[:, :3], np.linalg.norm(s[:, 26:29] - s[0, 26:29], axis=1)
        dp = np.linalg.norm(p - p[-1], axis=1)
        dt = np.diff(t, prepend=t[0])
        rows.append({"episode": e, "seconds": t[-1] - t[0], "force_max": f.max(),
                     "force_over_s": dt[f > FORCE_LIMIT].sum(), "path_m": np.linalg.norm(np.diff(p, axis=0), axis=1).sum()})
        m = dp < 0.03
        near.append(pd.DataFrame({"d_proxy": dp[m], "force": f[m]}))
    return pd.DataFrame(rows), pd.concat(near)


def lateral_probe(R):
    """Reward each definition gives for moving the plug 1 cm laterally toward the port from every logged
    stall-zone state (d < 7 cm, lateral >= 1 cm), axial offset unchanged. Medians."""
    from reward_features import geometry, shaping_potential, tier3_potential
    E_ = R[(R["d"] < 0.07) & (R["lateral"] >= 0.01)]
    out = {"ibraheem_cm_progress": [], "scorer": [], "recommended": []}
    for _, r in E_.iterrows():
        lat, ax = r["lateral"], r["axial"]
        d_a, d_b = np.hypot(lat, ax), np.hypot(lat - 0.01, ax)
        pa = [0, 0, 0, 0, 0, 0, d_a]
        pa[0], pa[2] = lat, ax
        pb = [0, 0, 0, 0, 0, 0, d_b]
        pb[0], pb[2] = lat - 0.01, ax
        d0, pt = r["d0"], r["port_type"]
        out["ibraheem_cm_progress"].append(100 * (d_a - d_b))
        out["scorer"].append(tier3_potential(pb, d0, pt) - tier3_potential(pa, d0, pt))
        out["recommended"].append(out["scorer"][-1] + shaping_potential(pb, d0, pt) - shaping_potential(pa, d0, pt))
    return {k: float(np.median(v)) for k, v in out.items()} | {"n_states": len(E_)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--agents", type=Path)
    ap.add_argument("--demos", type=Path)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    E, R = load_rollouts(args.rollouts)
    R = R.merge(E[["d0", "port_type"]], left_on="ep", right_index=True)
    R["lat_improve_mm"] = 1000 * (R.groupby("ep")["lateral"].shift(1) - R["lateral"])
    R["ax_improve_mm"] = 1000 * (R.groupby("ep")["axial"].shift(1) - R["axial"])
    E.to_csv(OUT / "episodes_rollouts.csv", index=False)
    R.to_csv(OUT / "chunks_rollouts.csv", index=False)
    summary = {"n_episodes": len(E), "n_chunks": len(R), "sources": E["source"].value_counts().to_dict(),
               "inserted": E["inserted"].value_counts().to_dict(), "with_wrench": int(E["has_wrench"].sum())}

    # 1. separation: does the return separate good from bad outcomes?
    E["partial_or_better"] = (E["tier3"] >= 38) | (E["inserted"] == "correct")
    E["at_entrance"] = E["tier3"] >= 20
    E["ret_ib_per_d0"] = E["return_ibraheem"] / (100 * E["d0"])
    sep = []
    for label in ["partial_or_better", "at_entrance"]:
        for col in ["return_ibraheem", "ret_ib_per_d0", "return_scorer", "return_recommended"]:
            sep.append({"outcome": label, "n_pos": int(E[label].sum()), "n": len(E), "return": col,
                        "auc": auc(E[label], E[col])})
    pd.DataFrame(sep).to_csv(OUT / "separation_auc.csv", index=False)

    # 2. correlation with the (replica) score, and with the start distance d0
    corr = []
    for col in ["return_ibraheem", "ret_ib_per_d0", "return_scorer", "return_recommended"]:
        for tgt in ["score_replica", "d0"]:
            rho, p = spearmanr(E[col], E[tgt])
            corr.append({"return": col, "vs": tgt, "spearman": rho, "p": p})
    pd.DataFrame(corr).to_csv(OUT / "correlations.csv", index=False)
    summary["replica_mean_per_trial_by_source"] = E.groupby("source")["score_replica"].mean().round(1).to_dict()

    # 3. sparsity and per-term magnitude (per chunk)
    R["r_ib_progress"] = R["progress_cm"]
    R["r_ib_force"] = R["reward_ibraheem"] - R["progress_cm"]  # force, insert bonus, stop penalty (residual)
    terms = {"ibraheem: progress (cm)": "r_ib_progress", "ibraheem: force/insert/stop": "r_ib_force",
             "scorer: tier-3 potential diff": "r_tier3", "scorer: force (-12 once)": "r_force",
             "scorer: tier-2 terminal bonus": "r_tier2_terminal", "recommended: + ALIGN/FAR shaping": "r_shaping"}
    mag = pd.DataFrame([{"term": k, "mean_abs_per_chunk": R[c].abs().mean(), "frac_nonzero": (R[c].abs() > 1e-3).mean(),
                         "share_of_abs_total": R[c].abs().sum()} for k, c in terms.items()])
    for who in ["ibraheem", "scorer|recommended"]:
        m = mag["term"].str.contains(who)
        mag.loc[m, "share_of_abs_total"] /= mag.loc[m, "share_of_abs_total"].sum()
    mag.to_csv(OUT / "term_magnitudes.csv", index=False)
    summary["frac_chunks_nonzero"] = {"ibraheem": float((R["reward_ibraheem"].abs() > 1e-3).mean()),
                                      "scorer": float((R["reward_scorer"].abs() > 1e-3).mean()),
                                      "recommended": float((R["reward_recommended"].abs() > 1e-3).mean())}

    # 4. near the port: stall analysis and reward vs distance
    near = R[R["d"] < 0.08].copy()
    near["d_bin_cm"] = (near["d"] * 100).round().astype(int)
    nb = near.groupby("d_bin_cm").agg(n=("d", "size"), lateral_mm=("lateral", lambda x: 1000 * x.median()),
                                      axial_mm=("axial", lambda x: 1000 * x.median()),
                                      r_ib=("reward_ibraheem", "mean"), r_ib_sd=("reward_ibraheem", "std"),
                                      r_sc=("reward_scorer", "mean"), r_sc_sd=("reward_scorer", "std"),
                                      r_rec=("reward_recommended", "mean"), r_rec_sd=("reward_recommended", "std"))
    nb.to_csv(OUT / "near_port_by_distance.csv")
    last = R[R["terminal"]]
    stall = last.groupby("port_type").agg(n=("d", "size"), d_final_cm=("d", lambda x: 100 * x.median()),
                                          lateral_mm=("lateral", lambda x: 1000 * x.median()),
                                          axial_mm=("axial", lambda x: 1000 * x.median()),
                                          lateral_under_5mm=("lateral", lambda x: (x < 0.005).mean()))
    stall.to_csv(OUT / "final_plug_offset_by_port.csv")
    # within the last 2 cm of the entrance: does either reward track lateral alignment?
    tail = R[(R["d"] < 0.07) & R["lat_improve_mm"].notna() & ~R["terminal"]]
    summary["near_port_chunks"] = len(tail)
    summary["near_port_spearman_reward_vs_lateral_improvement"] = {
        c: float(spearmanr(tail[c], tail["lat_improve_mm"])[0])
        for c in ["reward_ibraheem", "reward_scorer", "reward_recommended"]}
    summary["near_port_spearman_reward_vs_axial_improvement"] = {
        c: float(spearmanr(tail[c], tail["ax_improve_mm"])[0])
        for c in ["reward_ibraheem", "reward_scorer", "reward_recommended"]}
    # a pure lateral move of 1 cm at the stall point: how much reward does each definition give?
    summary["near_port_reward_per_cm_lateral_fix"] = lateral_probe(R)

    # 5. exploitability checks
    ex = {"force_over_limit_chunks": int((R["force_over_s"] > 0).sum()),
          "force_over_limit_chunks_with_positive_ibraheem_reward": int(((R["force_over_s"] > 0) & (R["reward_ibraheem"] > 0)).sum()),
          "episodes_safety_stopped": int((E["safety_stop"] != "").sum()),
          "safety_stopped_with_tier3_gt0": int(((E["safety_stop"] != "") & (E["tier3"] > 0)).sum()),
          "max_tier3_outside_xy_box": float(R.loc[~R["in_xy_box"], "phi_t3"].max()),
          "chunks_near_full_proximity_outside_xy_box": int(((R["phi_t3"] >= 24) & ~R["in_xy_box"]).sum()),
          "chunks_near_full_proximity": int((R["phi_t3"] >= 24).sum())}
    summary["exploit"] = ex

    # 6. per chunk variation
    pc = R.groupby("ep").agg(sd_ib=("reward_ibraheem", "std"), sd_sc=("reward_scorer", "std"),
                             sd_rec=("reward_recommended", "std"))
    stalled = R[R["progress_cm"].abs() < 0.1]
    summary["per_chunk"] = {"median_within_episode_sd_ibraheem": float(pc["sd_ib"].median()),
                            "median_within_episode_sd_scorer": float(pc["sd_sc"].median()),
                            "median_within_episode_sd_recommended": float(pc["sd_rec"].median()),
                            "frac_chunks_stalled(|progress|<1mm)": float(len(stalled) / len(R)),
                            "stalled_chunks_sd_ibraheem": float(stalled["reward_ibraheem"].std()),
                            "stalled_chunks_sd_scorer": float(stalled["reward_scorer"].std()),
                            "stalled_chunks_sd_recommended": float(stalled["reward_recommended"].std())}

    # ---- plots
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, name in [(axs[0], "return_ibraheem", "Current reward (progress + bonus - penalties)"),
                          (axs[1], "return_scorer", "Scorer-mirrored reward")]:
        bins = np.linspace(E[col].min(), E[col].max(), 30)
        ax.hist(E.loc[~E["at_entrance"], col], bins, color=GRAY, alpha=0.8, label="ends away from port")
        ax.hist(E.loc[E["at_entrance"] & ~E["partial_or_better"], col], bins, color=BLUE, alpha=0.8,
                label="ends at port entrance")
        ax.hist(E.loc[E["partial_or_better"], col], bins, color=GREEN, alpha=0.9, label="partial / full insertion")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("episode return")
        style(ax)
    axs[0].set_ylabel("episodes")
    axs[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "return_hist_by_outcome.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.scatter(100 * E["d0"], E["return_ibraheem"], s=10, color=BLUE, alpha=0.7, label="rollouts")
    if args.agents:
        dj = pd.read_json(args.agents / "dsrl_xvla/episodes.jsonl", lines=True)
        ax.scatter(100 * dj["d0"], dj["return"], s=10, color=ORANGE, alpha=0.5, label="DSRL training episodes")
    ax.set_xlabel("start distance d0 (cm)")
    ax.set_ylabel("episode return (current reward)")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "return_vs_start_distance.png", dpi=150)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    sub = R[(R["d"] < 0.08) & ~R["terminal"]]
    al = sub["in_xy_box"]
    for ax, col, name in [(axs[0], "reward_ibraheem", "current reward"), (axs[1], "reward_recommended", "recommended reward")]:
        ax.scatter(100 * sub.loc[~al, "d"], sub.loc[~al, col], s=6, color=GRAY, alpha=0.5, label="outside 5 mm x-y box")
        ax.scatter(100 * sub.loc[al, "d"], sub.loc[al, col], s=10, color=GREEN, alpha=0.9, label="inside 5 mm x-y box")
        ax.axvline(4.58, color=ORANGE, lw=1, ls="--")
        ax.set_title(f"{name}, non-terminal chunks", fontsize=10)
        ax.set_xlabel("plug-to-port distance d (cm)")
        style(ax)
    axs[0].set_ylabel("per-chunk reward")
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    axs[1].text(4.65, axs[1].get_ylim()[1] * 0.85, "SFP entrance (45.8 mm)", fontsize=8, color=ORANGE)
    fig.tight_layout()
    fig.savefig(OUT / "reward_vs_distance_near_port.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.scatter(1000 * last["lateral"], 1000 * last["axial"], s=12,
               c=[BLUE if p == "sfp" else ORANGE for p in last["port_type"]], alpha=0.8)
    ax.axvline(5, color=GRAY, lw=1, ls="--")
    ax.text(5.5, ax.get_ylim()[1] * 0.9 if ax.get_ylim()[1] > 0 else 5, "5 mm x-y tolerance", fontsize=8, color=GRAY)
    ax.set_xscale("log")
    ax.set_xlabel("final lateral offset |xy| plug-port (mm, log)")
    ax.set_ylabel("final axial offset z (mm)")
    ax.scatter([], [], color=BLUE, label="SFP")
    ax.scatter([], [], color=ORANGE, label="SC")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "final_offset_lateral_vs_axial.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(mag["term"], mag["share_of_abs_total"], color=[BLUE, BLUE, ORANGE, ORANGE, ORANGE])
    ax.set_xlabel("share of total |reward| (within each reward)")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "term_shares.png", dpi=150)

    if args.agents:
        rows = []
        for name in ["dsrl_xvla", "residual_xvla", "residual_v3"]:
            dj = pd.read_json(args.agents / f"{name}/episodes.jsonl", lines=True)
            b = np.polyfit(dj["d0"], dj["return"], 1)
            resid = dj["return"] - np.polyval(b, dj["d0"])
            r2 = 1 - resid.var() / dj["return"].var()
            half = len(dj) // 2
            rows.append({"run": name, "episodes": len(dj), "R2_return_from_d0": r2,
                         "return_first_half": dj["return"][:half].mean(), "return_second_half": dj["return"][half:].mean(),
                         "d0_adj_return_first_half": resid[:half].mean(), "d0_adj_return_second_half": resid[half:].mean(),
                         "d_final_cm_first_half": 100 * dj["d_final"][:half].median(),
                         "d_final_cm_second_half": 100 * dj["d_final"][half:].median(),
                         "inserted": int(dj["inserted"].sum())})
            if name == "dsrl_xvla":
                fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
                w = 20
                axs[0].plot(dj["episode"], dj["return"], color=GRAY, lw=0.6, alpha=0.6, label="raw return")
                axs[0].plot(dj["episode"], dj["return"].rolling(w).mean(), color=BLUE, lw=2, label=f"{w}-ep mean")
                axs[0].set_title("DSRL on X-VLA: raw return", fontsize=10)
                axs[1].plot(dj["episode"], resid, color=GRAY, lw=0.6, alpha=0.6)
                axs[1].plot(dj["episode"], resid.rolling(w).mean(), color=ORANGE, lw=2)
                axs[1].set_title(f"return minus start-distance fit (d0 explains R² = {r2:.2f})", fontsize=10)
                for a in axs:
                    a.set_xlabel("episode")
                    style(a)
                axs[0].legend(frameon=False, fontsize=8)
                fig.tight_layout()
                fig.savefig(OUT / "dsrl_curve_raw_vs_d0_adjusted.png", dpi=150)
        pd.DataFrame(rows).to_csv(OUT / "rl_runs_d0_confound.csv", index=False)

    if args.demos:
        D, near_d = demo_features(args.demos)
        D.to_csv(OUT / "episodes_demos.csv", index=False)
        summary["demos"] = {"n": len(D), "median_seconds": float(D["seconds"].median()),
                            "frac_force_over_20N_any": float((D["force_over_s"] > 0).mean()),
                            "frac_force_over_20N_gt_1s": float((D["force_over_s"] > 1.0).mean()),
                            "median_force_max_N": float(D["force_max"].median())}
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.scatter(100 * near_d["d_proxy"], near_d["force"], s=3, color=GREEN, alpha=0.3)
        ax.axhline(FORCE_LIMIT, color=ORANGE, lw=1, ls="--")
        ax.text(2.2, FORCE_LIMIT + 0.8, "20 N scorer threshold", fontsize=8, color=ORANGE)
        ax.set_xlabel("TCP distance to final seated pose (cm), CheatCode demos")
        ax.set_ylabel("|wrist force change| (N)")
        style(ax)
        fig.tight_layout()
        fig.savefig(OUT / "demos_force_near_insertion.png", dpi=150)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
