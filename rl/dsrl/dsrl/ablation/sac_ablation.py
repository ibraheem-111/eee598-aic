#!/usr/bin/env python3
"""CPU ablation: what drives the SAC α / critic blow-up seen in every DSRL agent? (pre-registered in README.md, Pre-registrations,
2026-11-21, "SAC ablation").

Agent: Ibraheem's ResidualSAC (eee598-aic policy/aic_smolvla/rl_agent.py @ e83ad59), imported unchanged and built
exactly as server.py builds it for DSRL: act_dim 600, scale 1.5 (actions tanh-bounded to ±1, noise = 1.5·a),
hidden 512, capacity 60,000, gaussian warm-up, warm-up 500, batch 256, utd 2, γ 0.97, lr 3e-4, initial α 1.
Its update() is replaced by `update` below, a line-by-line copy with switches; with the default switches it is
identical to his (checked by `selftest`: same parameters after the same updates from the same seed).

Toy environment (stands in for X-VLA + Gazebo, same interface sizes): one RL step = one chunk, 55 chunks per
episode, a time-out is a truncation (bootstraps, as in server.py), terminal only on success.
  state  e ∈ R² = sideways plug-port offset (m); start 2-4 cm in a random direction; the frozen "base policy" pulls
         e 15% per chunk towards a bias point b (|b| = 3 cm, random direction): the base ends ~3 cm beside the
         port, as X-VLA does. Noise w = 1.5·a ∈ [−1.5, 1.5]^600 moves e by P·w, P a fixed random 2×600 matrix
         scaled so that uniform noise moves ~2 mm per chunk (as measured for X-VLA at ±1.5), + 1 mm process noise.
  reward r = 0.5 + 20·(|e_prev| − |e|) per chunk (≈ 0.5 per step, the real runs' scale), +20 and terminal when
         |e| < 3 mm.
  obs    45 dims (as the real actor): 10·e, time fraction, 42 episode-constant nuisance features + small noise.
  priv   7 dims (critic only): 10·e, 10·b, 10·|e|, 0, 0.

Variants:  a his setting  b paper setting (H̄ −300, no α·log π in y)  c a without α·log π in y  d a with H̄ −300
           e a with fixed α 0.1   f1 a with time-outs treated as terminal   f2 a with τ halved (0.0025)
Logged per episode (one CSV per run): env steps, return, α, mean entropy over the updates, fraction of the
episode's action dims with |a| > 0.95 (within 5% of the ±1.5 bound); every 10 episodes on 256 replay samples:
mean |min Q(s, a~π)|, mean Q, r̄, E[log π], Bellman fixed point (r̄ − γ α E[log π])/(1 − γ) (r̄/(1 − γ) without
entropy backup).

    cd $AIC_ROOT/policy && nice -n 19 $AIC_ROOT/external/lerobot/.venv/bin/python \
        $AIC_ROOT/rl/dsrl/dsrl/ablation/sac_ablation.py run --variant a --seed 0 --episodes 300 --threads 2
    ... sac_ablation.py selftest
"""
import os
import argparse
import csv
import math
import sys
import tempfile
import time
from pathlib import Path
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[4]))

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(AIC_ROOT / "policy"))
from aic_smolvla.rl_agent import ResidualSAC  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
VARIANTS = {"a": {}, "b": {"backup": False, "target": -300.0}, "c": {"backup": False}, "d": {"target": -300.0},
            "e": {"fixed_alpha": 0.1}, "f1": {"timeout_terminal": True}, "f2": {"tau": 0.0025}}
EP_LEN, OBS, ACT = 55, 45, 600


def update(self, n, backup=True, fixed_alpha=None, tau=0.005):
    """His ResidualSAC.update (rl_agent.py lines 111-146) with switches; defaults = his code."""
    if self.size < self.batch:
        return {}
    stats = []
    for _ in range(n):
        idx = np.random.randint(0, self.size, self.batch)
        b = {k: torch.as_tensor(v[idx], device=self.device) for k, v in self.buf.items()}
        r, d = b["r"].squeeze(-1), b["d"].squeeze(-1)
        alpha = (torch.tensor([fixed_alpha], device=self.device) if fixed_alpha is not None
                 else self.log_alpha.exp().detach())
        with torch.no_grad():
            a2, logp2 = self.actor(b["o2"])
            qt = torch.min(self._q(self.q1_t, b["o2"], b["p2"], a2), self._q(self.q2_t, b["o2"], b["p2"], a2))
            y = r + self.gamma * (1 - d) * ((qt - alpha * logp2) if backup else qt)
        lq = F.mse_loss(self._q(self.q1, b["o"], b["p"], b["a"]), y) + \
            F.mse_loss(self._q(self.q2, b["o"], b["p"], b["a"]), y)
        self.opt_q.zero_grad()
        lq.backward()
        self.opt_q.step()
        a, logp = self.actor(b["o"])
        qa = torch.min(self._q(self.q1, b["o"], b["p"], a), self._q(self.q2, b["o"], b["p"], a))
        la = (alpha * logp - qa).mean()
        self.opt_a.zero_grad()
        la.backward()
        self.opt_a.step()
        if fixed_alpha is None:
            lalpha = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.opt_alpha.zero_grad()
            lalpha.backward()
            self.opt_alpha.step()
        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for w, wt in zip(net.parameters(), tgt.parameters()):
                    wt.mul_(1 - tau).add_(tau * w)
        self.updates += 1
        stats.append((lq.item(), la.item(), alpha.item(), -logp.mean().item()))
    s = np.mean(stats, 0)
    return {"q_loss": float(s[0]), "actor_loss": float(s[1]), "alpha": float(s[2]), "entropy": float(s[3])}


class ToyEnv:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        P = np.random.default_rng(12345).standard_normal((2, ACT))  # fixed "decoder", same for every run
        # uniform noise in ±1.5 has variance 0.75 per dim: scale P so the typical move is ~2 mm per chunk
        self.P = P / np.sqrt((P ** 2).sum(1, keepdims=True) * 0.75) * 0.002

    def reset(self):
        th, ph = self.rng.uniform(0, 2 * np.pi, 2)
        self.e = self.rng.uniform(0.02, 0.04) * np.array([np.cos(th), np.sin(th)])
        self.b = 0.03 * np.array([np.cos(ph), np.sin(ph)])
        self.feat = self.rng.standard_normal(42).astype(np.float32)
        self.k = 0
        return self._obs(), self._priv()

    def _obs(self):
        return np.concatenate([10 * self.e, [self.k / EP_LEN],
                               self.feat + 0.05 * self.rng.standard_normal(42)]).astype(np.float32)

    def _priv(self):
        return np.array([*(10 * self.e), *(10 * self.b), 10 * np.linalg.norm(self.e), 0, 0], np.float32)

    def step(self, a):
        prev = np.linalg.norm(self.e)
        self.e = self.e + 0.15 * (self.b - self.e) + self.P @ (1.5 * a) + 0.001 * self.rng.standard_normal(2)
        now = np.linalg.norm(self.e)
        self.k += 1
        success = now < 0.003
        r = 0.5 + 20 * (prev - now) + (20.0 if success else 0.0)
        return self._obs(), self._priv(), r, success, (self.k >= EP_LEN)


def q_diag(ag, cfg):
    n = ag.size
    idx = np.random.default_rng(0).integers(0, n, 256)
    T = lambda k: torch.as_tensor(ag.buf[k][idx])
    with torch.no_grad():
        a, logp = ag.actor(T("o"))
        q = torch.min(ag._q(ag.q1, T("o"), T("p"), a), ag._q(ag.q2, T("o"), T("p"), a))
    alpha = cfg.get("fixed_alpha") or float(ag.log_alpha.detach().exp())
    rbar, lp = float(ag.buf["r"][:n].mean()), float(logp.mean())
    fp = (rbar - ag.gamma * alpha * lp) / (1 - ag.gamma) if cfg.get("backup", True) else rbar / (1 - ag.gamma)
    return {"q_abs": float(q.abs().mean()), "q_mean": float(q.mean()), "reward_mean_buf": rbar, "logp_mean": lp,
            "q_fixed_point": fp}


def run(variant, seed, episodes, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = VARIANTS[variant]
    ag = ResidualSAC(tempfile.mkdtemp(prefix="sacabl_"), OBS, act_dim=ACT, scale=1.5, device="cpu",
                     capacity=60_000, hidden=512, gaussian_warmup=True)
    if "target" in cfg:
        ag.target_entropy = cfg["target"]
    if cfg.get("fixed_alpha") is not None:
        ag.log_alpha.data.fill_(math.log(cfg["fixed_alpha"]))
    upd = {k: cfg[k] for k in ("backup", "fixed_alpha", "tau") if k in cfg}
    env = ToyEnv(1000 + seed)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{variant}_s{seed}.csv"
    rows, steps, t0 = [], 0, time.time()
    for ep in range(1, episodes + 1):
        o, p = env.reset()
        ret, sat, done, k = 0.0, [], False, 0
        while not done:
            a = ag.act(o)
            o2, p2, r, success, timeout = env.step(a)
            term = success or (timeout and cfg.get("timeout_terminal", False))
            ag.add(o, p, a, r, o2, p2, term)
            ret += r; sat.append(float((np.abs(a) > 0.95).mean())); k += 1
            o, p, done = o2, p2, success or timeout
        steps += k
        st = update(ag, ag.utd * k, **upd) if ag.size >= ag.warmup else {}
        row = {"variant": variant, "seed": seed, "episode": ep, "env_steps": steps, "return": ret,
               "success": int(success), "alpha": st.get("alpha", float(ag.log_alpha.detach().exp())),
               "entropy": st.get("entropy", float("nan")), "q_loss": st.get("q_loss", float("nan")),
               "sat_frac": float(np.mean(sat)), "wall_s": time.time() - t0}
        if ep % 10 == 0 or ep == episodes:
            row.update(q_diag(ag, cfg))
        rows.append(row)
        if ep % 10 == 0 or ep == episodes:
            keys = list(dict.fromkeys(k2 for r_ in rows for k2 in r_))
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print(f"{variant} s{seed}: {episodes} episodes, {steps} steps, {time.time() - t0:.0f} s, final alpha "
          f"{rows[-1]['alpha']:.3g}, |Q| {rows[-1].get('q_abs', float('nan')):.3g}", flush=True)


def selftest():
    """Default switches reproduce his update exactly (same seed, same data, 20 updates)."""
    torch.set_num_threads(2)
    def make():
        torch.manual_seed(0); np.random.seed(0)
        ag = ResidualSAC(tempfile.mkdtemp(), OBS, act_dim=ACT, scale=1.5, device="cpu", hidden=64, batch=32,
                         warmup=10, gaussian_warmup=True)
        rng = np.random.default_rng(0)
        for _ in range(100):
            ag.add(rng.standard_normal(OBS), rng.standard_normal(7), rng.uniform(-1, 1, ACT), rng.standard_normal(),
                   rng.standard_normal(OBS), rng.standard_normal(7), bool(rng.random() < 0.05))
        return ag
    a1 = make(); np.random.seed(1); torch.manual_seed(1); s1 = ResidualSAC.update(a1, 20)
    a2 = make(); np.random.seed(1); torch.manual_seed(1); s2 = update(a2, 20)
    same = all(torch.equal(x, y) for m in ("actor", "q1", "q2", "q1_t", "q2_t")
               for x, y in zip(getattr(a1, m).parameters(), getattr(a2, m).parameters()))
    print("selftest:", "IDENTICAL" if same and torch.equal(a1.log_alpha, a2.log_alpha) else "DIFFERENT", s1, s2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "selftest"])
    ap.add_argument("--variant", default="a"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=300); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    run(a.variant, a.seed, a.episodes, a.threads) if a.cmd == "run" else selftest()
