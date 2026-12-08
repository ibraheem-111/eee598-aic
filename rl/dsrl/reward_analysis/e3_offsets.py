#!/usr/bin/env python3
"""E3 (claims ledger, 2026-11-22), offline from the existing eval episodes, no new runs: where do the failures end?

For each policy row of the final results table (same rows as final_criteria.py), it reports the final plug-to-port
offset split into lateral and depth, and a classification of every failed episode.

Frame: the scorer's port link, with the insertion axis vertical for both port types (asset SDFs). All 12 eval boards
have roll = pitch = 0 (eval_s100_n12.yaml), so the port frame's insertion axis is base_link z and the lateral
magnitude |xy| doesn't depend on the board's yaw. The geometry comes from the last logged chunk's privileged TF
(rl_steps.json priv = plug − tcp, port − tcp in base_link). That chunk is the episode's end: its distance equals
the recorded d_final, which matches the scorer's "Final plug port distance".
  lateral = |xy| of (plug − port), in mm
  depth   = height of the plug above the port ENTRANCE plane = (plug − port).z − entrance depth
            (SFP 45.8 mm, SC 15.6 mm, reward_features.ENTRANCE_DEPTH). Negative values are below the entrance.
Medians are taken over failed episodes, i.e. every episode without a correct-port insertion. The 95% CI resamples
episodes within each board (stratified, 10,000 reps, percentile), as eval_table.boot does.

Failure classes. The thresholds were fixed before the numbers were computed. Classes are applied in this order and
each episode gets the first that matches:
  wrong port      : the scorer's insertion event names another port
  contact / force : force safety stop (wrist force change ≥ 30 N), or the scorer's insertion-force penalty (> 20 N for
                    > 1 s), or an off-limit contact
  drift stop      : safety stop because the TCP drifted 40 cm from its start (not a contact)
  at face, lateral miss : depth ≤ 10 mm and lateral > 5 mm (the scorer's entrance xy tolerance)
  at face, aligned      : depth ≤ 10 mm and lateral ≤ 5 mm, not inserted
  never reached face    : depth > 10 mm
Sensitivity: the face threshold at 5 and 20 mm.

    .venv/bin/python reward_analysis/e3_offsets.py   # → results/e3_offsets.csv, e3_failure_classes.csv, e3_offsets.md
"""
import os
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from reward_features import ENTRANCE_DEPTH, XY_TOL, geometry
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))
RUNS_DIR = Path(os.environ.get("RUNS_DIR", AIC_ROOT / "outputs/runs"))

HERE = Path(__file__).resolve().parent
R = HERE / "results"
RUNS = RUNS_DIR
AIC = AIC_ROOT
FACE_MM, ALT_FACE = 10.0, (5.0, 20.0)
ROWS = [("Base X-VLA v4 (4 batches)", ["repro", "b15", "rec", "ent"], r"^xvla-aic-v4$"),
        ("Recap v1 retrained, 3 seeds", ["repro"], r"^xvla-recap-v1-repro-s\d-ckpt$"),
        ("DSRL ±1.5, original reward, 6 seeds", ["b15"], r"^dsrl-xvla-b1\.5-s\d$"),
        ("DSRL ±1.5, recommended reward, 6 seeds", ["rec"], r"^dsrl-xvla-b1\.5-rec-s\d$"),
        ("DSRL ±1.5, rec. reward, paper entropy, 3 seeds", ["ent"], r"^dsrl-xvla-b1\.5-rec-ent-s\d$")]
CLASSES = ["wrong port", "contact / force", "drift stop", "at face, lateral miss", "at face, aligned", "never reached face"]


def episode_rows(batch):
    eps = pd.read_csv(R / f"eval_s100_n12_{batch}_episodes.csv")
    out = []
    for (ck, k), g in eps.groupby(["checkpoint", "repeat"]):
        y = yaml.safe_load((AIC / f"outputs/rl/eval_eval_s100_n12_{batch}_{ck}_r{k}/round_000_s100/scoring.yaml").read_text())
        for _, e in g.iterrows():
            d = RUNS / f"eval_s100_n12_{batch}" / f"{ck}_r{k}" / e.episode
            s = json.loads((d / "rl_steps.json").read_text())
            dist, lat, ax, _, _ = geometry(s["steps"][-1]["priv"])
            assert abs(dist - s["summary"]["d_final"]) < 1e-3, (d, dist, s["summary"]["d_final"])
            assert abs(1000 * lat - e.lateral_mm) < 1e-3   # same geometry as the committed episode table
            t2 = y[f"trial_{e.board}"]["tier_2"]["categories"]
            m = re.search(r"distance: ([\d.]+)m", y[f"trial_{e.board}"]["tier_3"]["message"])
            out.append({"batch": batch, "checkpoint": ck, "repeat": k, "board": e.board, "port_type": e.port_type,
                        "inserted": e.inserted, "official_score": e.official_score,
                        "lateral_mm": 1000 * lat, "depth_mm": 1000 * (ax - ENTRANCE_DEPTH[e.port_type]),
                        "d_final_mm": 1000 * dist, "scorer_final_m": float(m.group(1)) if m else np.nan,
                        "safety_stop": s["summary"].get("safety_stop") or "",
                        "force_steps": s["summary"].get("force_steps", 0),
                        "force_penalty": float(t2["insertion force"]["score"]) < 0,
                        "offlimit_contact": float(t2["contacts"]["score"]) < 0})
    return pd.DataFrame(out)


def classify(r, face):
    if r.inserted == "wrong":
        return "wrong port"
    if "force" in str(r.safety_stop) or r.force_penalty or r.offlimit_contact:
        return "contact / force"
    if "drift" in str(r.safety_stop):
        return "drift stop"
    if r.depth_mm <= face:
        return "at face, lateral miss" if r.lateral_mm > 1000 * XY_TOL else "at face, aligned"
    return "never reached face"


def boot_median(df, col, reps=10_000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [g[col].to_numpy() for _, g in df.groupby("board")]
    vals = np.array([np.median(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])) for _ in range(reps)])
    return np.percentile(vals, [2.5, 97.5])


def main():
    allep = pd.concat([episode_rows(b) for b in ["repro", "b15", "rec", "ent"]], ignore_index=True)
    offs, cls = [], []
    for name, batches, pat in ROWS:
        d = allep[allep.batch.isin(batches) & allep.checkpoint.str.match(pat)]
        f = d[d.inserted != "correct"].copy()
        row = {"policy": name, "n": len(d), "failed": len(f)}
        for col in ("lateral_mm", "depth_mm"):
            lo, hi = boot_median(f, col)
            row |= {f"{col}_median": round(f[col].median(), 1), f"{col}_lo": round(lo, 1), f"{col}_hi": round(hi, 1)}
        for pt in ("sfp", "sc"):
            g = f[f.port_type == pt]
            row |= {f"{pt}_n": len(g), f"{pt}_lateral_median": round(g.lateral_mm.median(), 1),
                    f"{pt}_depth_median": round(g.depth_mm.median(), 1)}
        row["lateral_gt_depth"] = int((f.lateral_mm > f.depth_mm.clip(lower=0)).sum())
        offs.append(row)
        for face in (FACE_MM, *ALT_FACE):
            c = f.apply(classify, axis=1, face=face).value_counts()
            cls.append({"policy": name, "face_mm": face, "failed": len(f), **{k: int(c.get(k, 0)) for k in CLASSES},
                        "force_steps_any": int((f.force_steps > 0).sum())})
    o, c = pd.DataFrame(offs), pd.DataFrame(cls)
    allep.round(3).to_csv(R / "e3_episodes.csv", index=False)
    # Failure slide: base median lateral over ALL its episodes (insertions included), 4 batches pooled, board bootstrap
    base = allep[allep.checkpoint == "xvla-aic-v4"]
    lo, hi = boot_median(base, "lateral_mm")
    pd.DataFrame([{"policy": "xvla-aic-v4", "batches": "+".join(sorted(base.batch.unique())), "n": len(base),
                   "lateral_mm_median": round(base.lateral_mm.median(), 1), "lo": round(lo, 1), "hi": round(hi, 1),
                   "d_final_mm_median": round(base.d_final_mm.median(), 1)}]).to_csv(R / "e3_base_lateral_all.csv", index=False)
    o.to_csv(R / "e3_offsets.csv", index=False)
    c.to_csv(R / "e3_failure_classes.csv", index=False)
    md = ["| policy | n | failed | median lateral mm [95% CI] | median depth above entrance mm [95% CI] | lateral > depth |",
          "|---|---|---|---|---|---|"]
    for _, r in o.iterrows():
        md.append(f"| {r.policy} | {r.n} | {r.failed} | {r.lateral_mm_median} [{r.lateral_mm_lo}, {r.lateral_mm_hi}] | "
                  f"{r.depth_mm_median} [{r.depth_mm_lo}, {r.depth_mm_hi}] | {r.lateral_gt_depth}/{r.failed} |")
    md += ["", f"Failure classes (face threshold {FACE_MM:g} mm; counts of failed episodes):", "",
           "| policy | failed | " + " | ".join(CLASSES) + " |", "|---|---|" + "---|" * len(CLASSES)]
    for _, r in c[c.face_mm == FACE_MM].iterrows():
        md.append(f"| {r.policy} | {r.failed} | " + " | ".join(str(r[k]) for k in CLASSES) + " |")
    md += ["", "Sensitivity (face threshold 5 / 10 / 20 mm): never reached face, at face lateral miss", ""]
    for name in o.policy:
        s = c[c.policy == name].set_index("face_mm")
        md.append(f"- {name}: " + ", ".join(f"{s.loc[t, 'never reached face']} / {s.loc[t, 'at face, lateral miss']} @ {t:g} mm"
                                           for t in (5.0, 10.0, 20.0)))
    (R / "e3_offsets.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    gap = (allep.scorer_final_m - allep.d_final_mm / 1000).abs()
    big = allep[gap > 0.02]
    print(f"\nscorer final distance vs last chunk: median |diff| {1000 * gap.median():.1f} mm; > 2 cm in {len(big)}/{len(allep)}, "
          f"of which force stops {big.safety_stop.astype(str).str.contains('force').sum()}")


if __name__ == "__main__":
    main()
