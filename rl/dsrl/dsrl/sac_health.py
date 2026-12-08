#!/usr/bin/env python3
"""Is the SAC agent learning from the reward? For every trained DSRL / residual agent:

- from the training log (episodes.jsonl): median critic loss over the first and last 20 episodes, entropy
  temperature alpha at the start and end;
- from the saved agent (agent.pt + buffer.npz, $AIC_DATA/dsrl_agents/<name>): on 512 states drawn from its own
  replay buffer, the policy's log-probability (minus the entropy), alpha * logp (the entropy term in the critic
  target), the critic's Q value, and the per-step reward in the buffer.

It also splits log pi into the Gaussian part and the tanh correction (-sum log(1 - a^2 + 1e-6), up to +13.8 per
dimension at the bound), and reports how many noise dimensions sit within 5% of the +-bound (|a| > 0.95; sampled,
deterministic, and the actions stored in the buffer), the mean pre-tanh std and |mu|.

If |alpha * logp| and Q are orders of magnitude larger than the reward, the critic is fitting the entropy bonus and
the reward has almost no say in the actor's update. Ibraheem's agent code (eee598-aic policy/aic_smolvla/rl_agent.py
@ e83ad59) uses target_entropy = -act_dim: -600 for DSRL (30 x 20 noise), -3 for the residual agent.

Needs torch: run with the LeRobot venv, from $AIC_ROOT/policy (imports his Actor / mlp unchanged):
    cd $AIC_ROOT/policy && $AIC_ROOT/external/lerobot/.venv/bin/python $AIC_ROOT/rl/dsrl/dsrl/sac_health.py
Writes reward_analysis/results/sac_health.csv.
"""
import os
import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from aic_smolvla.rl_agent import PRIV_DIM, Actor, mlp  # noqa: E402
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))

HOME = Path.home()
AGENTS = HOME / "aic_data/dsrl_agents"
LOGS = {**{f"dsrl-xvla-b1.5-s{i}": AIC_ROOT / f"outputs/rl/dsrl_b1.5_s{i}/agent/episodes.jsonl" for i in range(6)},
        **{f"dsrl-xvla-b1.5-rec-s{i}": AIC_ROOT / f"outputs/rl/dsrl_b1.5_rec_s{i}/agent/episodes.jsonl"
           for i in range(6)},
        **{f"dsrl-xvla-b5-s{i}": AIC_ROOT / f"outputs/rl/dsrl_b5_s{i}/agent/episodes.jsonl" for i in range(3)},
        **{f"dsrl-xvla-b1.5-rec-ent-s{i}": AIC_ROOT / f"outputs/rl/dsrl_b1.5_rec_ent_s{i}/agent/episodes.jsonl"
           for i in range(3)},
        "dsrl-xvla-b1.5-nov15": HOME / "aic_data/rl_agents/dsrl_xvla/episodes.jsonl",
        "residual-xvla-nov12": HOME / "aic_data/rl_agents/residual_xvla/episodes.jsonl"}
OUT = Path(__file__).resolve().parents[1] / "reward_analysis/results/sac_health.csv"


def main():
    torch.manual_seed(0)
    rows = []
    for name, log in LOGS.items():
        r = {"agent": name}
        if not log.exists() and not (AGENTS / name).exists():
            continue
        if log.exists():
            L = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
            q = [e["q_loss"] for e in L if e.get("q_loss") is not None]
            a = [e["alpha"] for e in L if e.get("alpha") is not None]
            r.update(episodes=len(L), q_loss_first20=st.median(q[:20]) if q else None,
                     q_loss_last20=st.median(q[-20:]) if q else None,
                     alpha_first=a[0] if a else None, alpha_last=a[-1] if a else None)
        d = AGENTS / name
        if (d / "agent.pt").exists() and (d / "buffer.npz").exists():
            ck = torch.load(d / "agent.pt", map_location="cpu", weights_only=False)
            buf = np.load(d / "buffer.npz")
            n = int(buf["size"])
            if n:
                o, p, rew = torch.as_tensor(buf["o"][:n]), torch.as_tensor(buf["p"][:n]), buf["r"][:n, 0]
                od, ad = o.shape[1], buf["a"].shape[1]
                actor = Actor(od, ad, ck["actor"]["net.0.weight"].shape[0])
                actor.load_state_dict(ck["actor"])
                q1 = mlp(od + PRIV_DIM + ad, 1, ck["q1"]["0.weight"].shape[0])
                q1.load_state_dict(ck["q1"])
                idx = torch.randint(0, n, (512,))
                with torch.no_grad():
                    act, logp = actor(o[idx])
                    qv = q1(torch.cat([o[idx], p[idx], act], -1)).squeeze(-1)
                    # decomposition, same formulas as Actor.forward
                    mu, log_std = actor.net(o[idx]).chunk(2, -1)
                    log_std = log_std.clamp(-5, 1)
                    u = mu + log_std.exp() * torch.randn_like(mu)
                    a_s = torch.tanh(u)
                    gauss = (-0.5 * ((u - mu) / log_std.exp()) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
                    tanh_corr = -torch.log(1 - a_s.pow(2) + 1e-6).sum(-1)
                    a_det = torch.tanh(mu)
                    stored = torch.as_tensor(buf["a"][:n])[idx]
                alpha = float(ck["log_alpha"].exp())
                r.update(act_dim=ad, target_entropy=(-ad / 2 if "rec-ent" in str(d) else -ad), entropy=-float(logp.mean()), alpha_saved=alpha,
                         entropy_term=abs(alpha * float(logp.mean())), q_mean=float(qv.mean()),
                         reward_mean=float(rew.mean()), reward_sd=float(rew.std()),
                         sat_sampled=float((a_s.abs() > 0.95).float().mean()),   # within 5% of the bound
                         sat_deterministic=float((a_det.abs() > 0.95).float().mean()),
                         sat_buffer=float((stored.abs() > 0.95).float().mean()),  # actions actually taken
                         std_pre_tanh_mean=float(log_std.exp().mean()),
                         log_std_at_max=float((log_std >= 1 - 1e-6).float().mean()),
                         log_std_at_min=float((log_std <= -5 + 1e-6).float().mean()),
                         mu_abs_mean=float(mu.abs().mean()), mu_abs_gt3=float((mu.abs() > 3).float().mean()),
                         logp_gauss=float(gauss.mean()), logp_tanh_corr=float(tanh_corr.mean()),
                         logp_total=float((gauss + tanh_corr).mean()))
        rows.append(r)
        print({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in r.items()})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
