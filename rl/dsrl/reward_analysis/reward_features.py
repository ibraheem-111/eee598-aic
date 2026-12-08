"""Per-chunk reward features for AIC cable insertion, mirroring the official scorer.

Scorer source: intrinsic-dev/aic @ e914548, aic_scoring/src/ScoringTier2.cc (ComputeScore and the Get*Score
functions). Constants below are copied from there; the port-entrance depths come from the asset SDFs
(aic_assets/models/SC Port/model.sdf, NIC Card/model.sdf).

One RL step = one action chunk (~1 s), matching RunResidualRL / the DSRL server. Inputs per episode are the
files RunResidualRL records: rl_steps.json (per chunk: true plug-port distance d and privileged positions,
from ground-truth TF), data.npz (10 Hz: TCP pose, TCP velocity, wrist wrench) and meta.json (insertion events).

The composed reward is potential-based on the scorer's own Tier 3 function, so an episode's return equals
the scorer-replica score (minus the 1-point validity tier and the off-limit contact term, which isn't logged).
numpy only, so a ChunkEnv can call `chunk_reward` online.
"""

import json
from pathlib import Path

import numpy as np

# ScoringTier2.cc constants
PROX_MAX = 25.0                 # GetDistanceScore kClosestTaskScore
PARTIAL_MIN, PARTIAL_MAX = 38.0, 50.0
INSERT_OK, INSERT_WRONG = 75.0, -12.0
XY_TOL = 0.005                  # kEntranceXYTol
FORCE_LIMIT, FORCE_SECONDS, FORCE_PENALTY = 20.0, 1.0, -12.0
CONTACT_PENALTY = -24.0         # not computable from our logs
DUR_MIN, DUR_MAX, DUR_SCORE = 5.0, 60.0, 12.0
JERK_MAX, JERK_SCORE = 50.0, 6.0
EFF_SCORE = 6.0
# |port_entrance.z - port.z| (scorer's distance_threshold): the entrance link's offset from the port link along
# the insertion axis (vertical for both ports), in SC Port/model.sdf and NIC Card Mount/model.sdf.
ENTRANCE_DEPTH = {"sc": 0.01564, "sfp": 0.0458}

# Recommended additions (ours, not the scorer's): potentials that fill the two places where the scorer's own
# Tier 3 potential is flat. ALIGN: lateral alignment near the port (the scorer's proximity term only sees the
# Euclidean distance to the port bottom, so a plug 2 cm beside the SFP entrance already earns ~25/25).
# FAR: progress over the first half of the approach, where proximity is still 0.
ALIGN_W, ALIGN_RANGE, ALIGN_GATE = 12.0, 0.03, 0.03   # points, lateral range (m), active within entrance + 3 cm
FAR_W = 10.0


def _lin(max_score, min_score, max_range, min_range, x):
    """CalculateInverseProportionalScore: max_score at x <= min_range, min_score at x >= max_range."""
    if x >= max_range:
        return min_score
    if x <= min_range:
        return max_score
    return min_score + (max_range - x) / (max_range - min_range) * (max_score - min_score)


def geometry(priv):
    """priv = [plug - tcp (3), port - tcp (3), d] in base_link -> (d, lateral |xy| offset, axial z offset, dx, dy)."""
    priv = np.asarray(priv, float)
    rel = priv[0:3] - priv[3:6]          # plug - port
    return float(priv[6]), float(np.hypot(rel[0], rel[1])), float(rel[2]), float(rel[0]), float(rel[1])


def tier3_potential(priv, d0, port_type, inserted=None):
    """Tier 3 score if the episode ended in this state (ComputeTier3Score / GetDistanceScore)."""
    if inserted == "correct":
        return INSERT_OK
    if inserted == "wrong":
        return INSERT_WRONG
    d, _, dz, dx, dy = geometry(priv)
    thr = ENTRANCE_DEPTH.get(port_type, ENTRANCE_DEPTH["sc"])
    if abs(dx) < XY_TOL and abs(dy) < XY_TOL and dz < thr and dz > -0.01:
        return _lin(PARTIAL_MAX, PARTIAL_MIN, thr, 0.0, dz)
    r = 0.5 * d0
    return _lin(PROX_MAX, 0.0, thr + r, thr, d)


def shaping_potential(priv, d0, port_type):
    """ALIGN + FAR potentials (see constants above)."""
    d, lat, dz, _, _ = geometry(priv)
    thr = ENTRANCE_DEPTH.get(port_type, ENTRANCE_DEPTH["sc"])
    align = ALIGN_W * max(0.0, 1.0 - lat / ALIGN_RANGE) if dz < thr + ALIGN_GATE else 0.0
    return align + FAR_W * max(0.0, 1.0 - d / d0)


def jerk_score(t, vel):
    """Approximate GetTrajectoryJerkScore from 10 Hz TCP velocity (scorer: 500 Hz, 15-sample quadratic fit).
    Quadratic fit over 5 samples (0.4 s); jerk = 2 * c2, gated at speed > 0.01 m/s."""
    t, v = np.asarray(t, float), np.asarray(vel, float)[:, :3]
    k, num, den = 2, 0.0, 0.0
    for i in range(k, len(t) - k):
        if np.linalg.norm(v[i]) <= 0.01:
            continue
        dt = t[i - k:i + k + 1] - t[i]
        A = np.stack([np.ones_like(dt), dt, dt * dt], 1)
        c, *_ = np.linalg.lstsq(A, v[i - k:i + k + 1], rcond=None)
        w = (t[i + k] - t[i - k]) / (2 * k + 1)
        num += np.linalg.norm(2 * c[2]) * w
        den += w
    if den < 1e-6:
        return 0.0, float("nan")
    j = num / den
    return _lin(JERK_SCORE, 0.0, JERK_MAX, 0.0, j), j


def insertion_kind(meta):
    """'correct' / 'wrong' / None from the recorded /scoring/insertion_event strings ("<module>/<port>")."""
    ev = [e for e in meta.get("insertion_events", []) if e]
    if not ev:
        return None
    task = meta["task"]
    tok = [s for s in ev[0].split("/") if s]
    return "correct" if tok[:2] == [task["target_module_name"], task["port_name"]] else "wrong"


def load_episode(d):
    d = Path(d)
    steps = json.loads((d / "rl_steps.json").read_text())
    z = np.load(d / "data.npz")
    meta = json.loads((d / "meta.json").read_text())
    return {"dir": d, "meta": meta, "summary": steps["summary"], "steps": steps["steps"],
            "t": z["sim_t"], "pose": z["state"][:, :3],
            "vel": z["tcp_velocity"] if "tcp_velocity" in z.files else z["state"][:, 7:13],
            "wrench": z["wrench"] if "wrench" in z.files else None}


def episode_features(ep):
    """One row per chunk: scorer-term features, the composed scorer-mirrored reward and Ibraheem's reward."""
    st, summ, meta = ep["steps"], ep["summary"], ep["meta"]
    pt, d0 = summ.get("port_type"), summ["d0"]
    ins = insertion_kind(meta)
    t, pose, w = ep["t"], ep["pose"], ep["wrench"]
    f = np.linalg.norm(w[:, :3] - w[0, :3], axis=1) if w is not None else None
    t0 = st[0]["sim_t"] - (st[1]["sim_t"] - st[0]["sim_t"] if len(st) > 1 else 1.0)
    rows, phi_prev, over_cum, force_hit, d_prev, psi_prev = [], 0.0, 0.0, False, d0, 0.0
    for k, s in enumerate(st):
        lo, hi = (st[k - 1]["sim_t"] if k else t0), s["sim_t"]
        m = (t > lo) & (t <= hi)
        idx = np.flatnonzero(m)
        dt = np.diff(t, prepend=t[0])[idx]
        over = float(dt[f[idx] > FORCE_LIMIT].sum()) if f is not None and len(idx) else 0.0
        fmax = float(f[idx].max()) if f is not None and len(idx) else np.nan
        path = float(np.linalg.norm(np.diff(pose[max(idx[0] - 1, 0):idx[-1] + 1], axis=0), axis=1).sum()) if len(idx) else 0.0
        last = k == len(st) - 1
        phi = tier3_potential(s["priv"], d0, pt, ins if last else None)
        r_t3 = phi - phi_prev
        over_cum += over
        r_force = 0.0
        if not force_hit and over_cum > FORCE_SECONDS:
            r_force, force_hit = FORCE_PENALTY, True
        psi = shaping_potential(s["priv"], d0, pt)
        d, lat, dz, dx, dy = geometry(s["priv"])
        rows.append({"k": k, "d": d, "lateral": lat, "axial": dz, "in_xy_box": abs(dx) < XY_TOL and abs(dy) < XY_TOL, "progress_cm": 100 * (d_prev - d),
                     "phi_t3": phi, "r_tier3": r_t3, "force_over_s": over, "force_max": fmax, "r_force": r_force,
                     "path": path, "r_tier2_terminal": 0.0, "r_shaping": psi - psi_prev,
                     "reward_ibraheem": s["reward"], "terminal": last})
        phi_prev, d_prev, psi_prev = phi, d, psi
    # terminal Tier 2 bonuses, only if Tier 3 > 0 (scorer gates them on it)
    T = summ.get("sim_seconds", st[-1]["sim_t"] - t0)
    plen = sum(r["path"] for r in rows)
    js, jerk = jerk_score(t, ep["vel"])
    bonus = {"duration": _lin(DUR_SCORE, 0.0, DUR_MAX, DUR_MIN, T),
             "jerk": js, "efficiency": _lin(EFF_SCORE, 0.0, 1.0 + d0, d0, plen)}
    if phi_prev > 0:
        rows[-1]["r_tier2_terminal"] = sum(bonus.values())
    for r in rows:
        r["reward_scorer"] = r["r_tier3"] + r["r_force"] + r["r_tier2_terminal"]
        r["reward_recommended"] = r["reward_scorer"] + r["r_shaping"]
    epi = {"dir": str(ep["dir"]), "port_type": pt, "d0": d0, "d_final": summ["d_final"], "d_min": summ["d_min"],
           "inserted": ins or "none", "safety_stop": summ.get("safety_stop") or "", "seconds": T, "path_m": plen,
           "jerk_ms3": jerk, "force_over_s": over_cum, "has_wrench": w is not None,
           "tier3": phi_prev, "force_pen": FORCE_PENALTY if force_hit else 0.0,
           **{f"bonus_{k}": (v if phi_prev > 0 else 0.0) for k, v in bonus.items()},
           "return_scorer": sum(r["reward_scorer"] for r in rows),
           "return_ibraheem": sum(r["reward_ibraheem"] for r in rows),
           "return_recommended": sum(r["reward_recommended"] for r in rows),
           "zero_residual": summ.get("zero_residual"), "n_chunks": len(rows)}
    epi["score_replica"] = 1.0 + epi["return_scorer"]   # + validity; off-limit contacts not logged
    return rows, epi


def chunk_reward(priv_prev, priv, d0, port_type, inserted=None, force_over_cum=0.0, force_hit=False, shaping=True):
    """Online form for a ChunkEnv (the recommended reward): Tier 3 potential difference, optional ALIGN + FAR
    shaping, plus the one-time force penalty. Returns (reward, force_hit). Add the Tier 2 terminal bonuses at
    episode end if the final Tier 3 potential > 0."""
    def pot(p, ins=None):
        return tier3_potential(p, d0, port_type, ins) + (shaping_potential(p, d0, port_type) if shaping else 0.0)
    r = pot(priv, inserted) - (pot(priv_prev) if priv_prev is not None else 0.0)
    if not force_hit and force_over_cum > FORCE_SECONDS:
        return r + FORCE_PENALTY, True
    return r, force_hit
