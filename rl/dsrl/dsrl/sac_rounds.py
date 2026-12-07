#!/usr/bin/env python3
"""Per-round SAC diagnostics for DSRL agents, from the saved agent.pt + buffer.npz (CPU only, read-only).

Metrics on 512 states drawn from the agent's own replay buffer (torch seed 0):
  sat_sampled / sat_det   fraction of noise dimensions within 5% of the ±bound (|tanh(u)| > 0.95), sampled / deterministic
  mu_abs                  mean |pre-tanh mean|;  std  mean pre-tanh std
  entropy                 −mean log π (Gaussian part + tanh correction, as his Actor.forward)
  alpha                   entropy temperature
  target_abs              mean |critic target| y, computed as that agent's update computes it:
                            his setting:   y = r + γ(1−d)(min Q'(o2, a2) − α log π(a2|o2))
                            paper setting: y = r + γ(1−d) min Q'(o2, a2)        (dsrl/sac_fix, no entropy backup)
  entropy_part_abs        mean |γ(1−d) α log π(a2|o2)| (0 for the paper setting)
  reward_mean, reward_abs mean reward and mean |reward| of the same transitions;  target_over_reward = target_abs / reward_abs

    # live, during dsrl/run_ent.sh: one row per finished training round (scoring.yaml present, agent.pt quiet ≥ 15 s)
    cd $AIC_ROOT/policy && CUDA_VISIBLE_DEVICES= $AIC_ROOT/external/lerobot/.venv/bin/python \
        $AIC_ROOT/rl/dsrl/dsrl/sac_rounds.py watch     # → reward_analysis/results/sac_rounds_ent.csv
    # final agents of the earlier runs (his setting), same metrics
    ... sac_rounds.py final                            # → reward_analysis/results/sac_final_targets.csv
    ... sac_rounds.py bellman   # fixed-point check of his soft Bellman target → results/sac_bellman_check.csv
"""
import os
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from aic_smolvla.rl_agent import PRIV_DIM, Actor, mlp  # noqa: E402
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))
LOGS_DIR = Path(os.environ.get("LOGS_DIR", AIC_ROOT / "logs"))

HOME = Path.home()
RES = Path(__file__).resolve().parents[1] / "reward_analysis/results"
GAMMA = 0.97  # his ResidualSAC default; server.py doesn't override it
LOG = LOGS_DIR / "dsrl_b1.5_rec_ent.log"


def metrics(agent_dir, backup_entropy):
    for attempt in range(5):  # the server may be writing the files
        try:
            ck = torch.load(agent_dir / "agent.pt", map_location="cpu", weights_only=False)
            buf = np.load(agent_dir / "buffer.npz")
            n = int(buf["size"])
            arr = {k: torch.as_tensor(buf[k][:n]) for k in ("o", "p", "a", "r", "o2", "p2", "d")}
            break
        except Exception:
            time.sleep(5)
    else:
        raise RuntimeError(f"could not read {agent_dir}")
    od, ad = arr["o"].shape[1], arr["a"].shape[1]
    h = ck["actor"]["net.0.weight"].shape[0]
    actor = Actor(od, ad, h); actor.load_state_dict(ck["actor"])
    hq = ck["q1"]["0.weight"].shape[0]
    q1t, q2t = mlp(od + PRIV_DIM + ad, 1, hq), mlp(od + PRIV_DIM + ad, 1, hq)
    q1t.load_state_dict(ck["q1_t"]); q2t.load_state_dict(ck["q2_t"])
    alpha = float(ck["log_alpha"].exp())
    torch.manual_seed(0)
    idx = torch.randint(0, n, (512,))
    b = {k: v[idx] for k, v in arr.items()}
    with torch.no_grad():
        mu, log_std = actor.net(b["o"]).chunk(2, -1)
        log_std = log_std.clamp(-5, 1)
        _, logp = actor(b["o"])
        u = mu + log_std.exp() * torch.randn_like(mu)
        a2, logp2 = actor(b["o2"])
        qt = torch.min(q1t(torch.cat([b["o2"], b["p2"], a2], -1)), q2t(torch.cat([b["o2"], b["p2"], a2], -1))).squeeze(-1)
        r, d = b["r"].squeeze(-1), b["d"].squeeze(-1)
        ent_part = GAMMA * (1 - d) * alpha * logp2 if backup_entropy else torch.zeros_like(r)
        y = r + GAMMA * (1 - d) * qt - ent_part
    return {"episodes": ck["episodes"], "updates": ck["updates"], "alpha": alpha, "entropy": -float(logp.mean()),
            "target_entropy": -ad / 2 if not backup_entropy else -ad,
            "sat_sampled": float((torch.tanh(u).abs() > 0.95).float().mean()),
            "sat_det": float((torch.tanh(mu).abs() > 0.95).float().mean()),
            "mu_abs": float(mu.abs().mean()), "std": float(log_std.exp().mean()),
            "target_abs": float(y.abs().mean()), "entropy_part_abs": float(ent_part.abs().mean()),
            "reward_mean": float(r.mean()), "reward_abs": float(r.abs().mean()),
            "target_over_reward": float(y.abs().mean() / max(r.abs().mean(), 1e-9))}


def write(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def watch():
    out = RES / "sac_rounds_ent.csv"
    rows, done = [], set()
    if out.exists():
        rows = list(csv.DictReader(open(out)))
        done = {(r["seed"], r["round"]) for r in rows}
    while True:
        for s in range(3):
            run = AIC_ROOT / f"outputs/rl/dsrl_b1.5_rec_ent_s{s}"
            for rd in sorted(run.glob("round_*")):
                key = (str(s), rd.name)
                ag = run / "agent/agent.pt"
                if key in done or not (rd / "scoring.yaml").exists() or not ag.exists():
                    continue
                if time.time() - ag.stat().st_mtime < 15:
                    continue
                m = metrics(run / "agent", backup_entropy=False)
                rows.append({"seed": s, "round": rd.name, "time": time.strftime("%F %T"), **m})
                done.add(key)
                write(rows, out)
                print(f"s{s} {rd.name}: " + ", ".join(f"{k} {v:.4g}" for k, v in m.items() if isinstance(v, float)),
                      flush=True)
        if LOG.exists() and ("ent all done" in LOG.read_text() or "HARD STOP" in LOG.read_text()):
            print("run finished, watcher exits", flush=True)
            return
        time.sleep(20)


def bellman():
    """Fixed-point check of his soft Bellman target y = r + γ(1−d)(min Q' − α log π'): with few terminals,
    Q ≈ (r̄ − γ α E[log π]) / (1 − γ). Compared with the measured min(Q1, Q2)(s, a ~ π) on 512 buffer states."""
    rows = []
    for d in sorted((HOME / "aic_data/dsrl_agents").glob("dsrl-xvla-*")):
        if "rec-ent" in d.name or not (d / "buffer.npz").exists() or int(np.load(d / "buffer.npz")["size"]) == 0:
            continue
        ck = torch.load(d / "agent.pt", map_location="cpu", weights_only=False)
        buf = np.load(d / "buffer.npz"); n = int(buf["size"])
        arr = {k: torch.as_tensor(buf[k][:n]) for k in ("o", "p", "r", "d")}
        od, ad = arr["o"].shape[1], buf["a"].shape[1]
        actor = Actor(od, ad, ck["actor"]["net.0.weight"].shape[0]); actor.load_state_dict(ck["actor"])
        hq = ck["q1"]["0.weight"].shape[0]
        q1, q2 = mlp(od + PRIV_DIM + ad, 1, hq), mlp(od + PRIV_DIM + ad, 1, hq)
        q1.load_state_dict(ck["q1"]); q2.load_state_dict(ck["q2"])
        alpha = float(ck["log_alpha"].exp())
        torch.manual_seed(0)
        idx = torch.randint(0, n, (512,))
        with torch.no_grad():
            a, logp = actor(arr["o"][idx])
            x = torch.cat([arr["o"][idx], arr["p"][idx], a], -1)
            q = torch.min(q1(x), q2(x)).squeeze(-1)
        rbar, lp, term = float(arr["r"].mean()), float(logp.mean()), float(arr["d"].mean())
        pred = (rbar - GAMMA * alpha * lp) / (1 - GAMMA)
        rows.append({"agent": d.name, "gamma": GAMMA, "alpha": alpha, "logp_mean": lp, "reward_mean": rbar,
                     "terminal_frac": term, "q_predicted": pred, "q_measured": float(q.mean()),
                     "measured_over_predicted": float(q.mean()) / pred, "reward_only_q": rbar / (1 - GAMMA)})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    write(rows, RES / "sac_bellman_check.csv")


def final():
    rows = []
    for d in sorted((HOME / "aic_data/dsrl_agents").glob("dsrl-xvla-*")):
        if "rec-ent" in d.name or not (d / "buffer.npz").exists() or int(np.load(d / "buffer.npz")["size"]) == 0:
            continue
        rows.append({"agent": d.name, **metrics(d, backup_entropy=True)})
        print(rows[-1]["agent"], {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
    write(rows, RES / "sac_final_targets.csv")


if __name__ == "__main__":
    {"watch": watch, "final": final, "bellman": bellman}[sys.argv[1]]()
