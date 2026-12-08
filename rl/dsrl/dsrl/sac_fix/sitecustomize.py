"""DSRL entropy fix, applied to Ibraheem's agent without editing his repo (pre-registered in README.md, Pre-registrations,
2026-11-21, "DSRL ±1.5, recommended reward, paper entropy setting").

Active only when AIC_SAC_FIX=paper and this folder is on PYTHONPATH (dsrl/run_dsrl.sh with SAC_FIX=paper does both;
the server inherits it). When aic_smolvla.rl_agent is imported, ResidualSAC is patched to the DSRL paper code's
setting (Chinmay-Prashanth/dsrl_pi0 @ 8ac1702, jaxrl2 pixel_sac, LIBERO default):

  - target entropy = -act_dim / 2 ('auto' in pixel_sac_learner.py), instead of -act_dim;
  - no entropy term in the critic target (backup_entropy=False in critic_updater.py):
        y = r + gamma (1 - d) min(Q1', Q2')     instead of   ... (min(Q1', Q2') - alpha * log pi')

Everything else is his code unchanged (actor/critic nets, log-std clamp [-5, 1], 2 critics with min, lr, batch, utd,
warm-up, tau 0.005, initial alpha 1). The paper also uses 10 critics with mean reduction and log-std in [-20, 2];
those are not adopted. Any other process (the ROS policy node, eval) is unaffected: nothing happens unless the env
var is set, and eval never calls update().

Ubuntu's system sitecustomize (apport hook) is chained so nothing else changes.
"""
import importlib.abc
import importlib.util
import os
import sys


def _patch(mod):
    import torch
    import torch.nn.functional as F
    import numpy as np

    cls = mod.ResidualSAC
    init0 = cls.__init__

    def __init__(self, *a, **k):
        init0(self, *a, **k)
        self.target_entropy = -float(self.act_dim) / 2
        print(f"[sac_fix] paper entropy setting: target_entropy {self.target_entropy}, no entropy backup", flush=True)

    def update(self, n):  # his ResidualSAC.update with the entropy term removed from the critic target
        if self.size < self.batch:
            return {}
        stats = []
        for _ in range(n):
            idx = np.random.randint(0, self.size, self.batch)
            b = {k: torch.as_tensor(v[idx], device=self.device) for k, v in self.buf.items()}
            r, d = b["r"].squeeze(-1), b["d"].squeeze(-1)
            alpha = self.log_alpha.exp().detach()
            with torch.no_grad():
                a2, _ = self.actor(b["o2"])
                qt = torch.min(self._q(self.q1_t, b["o2"], b["p2"], a2), self._q(self.q2_t, b["o2"], b["p2"], a2))
                y = r + self.gamma * (1 - d) * qt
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
            lalpha = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.opt_alpha.zero_grad()
            lalpha.backward()
            self.opt_alpha.step()
            with torch.no_grad():
                for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                    for w, wt in zip(net.parameters(), tgt.parameters()):
                        wt.mul_(0.995).add_(0.005 * w)
            self.updates += 1
            stats.append((lq.item(), la.item(), alpha.item(), -logp.mean().item()))
        s = np.mean(stats, 0)
        return {"q_loss": float(s[0]), "actor_loss": float(s[1]), "alpha": float(s[2]), "entropy": float(s[3])}

    cls.__init__, cls.update = __init__, update


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "aic_smolvla.rl_agent":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        sys.meta_path.insert(0, self)
        if spec is None:
            return None
        exec0 = spec.loader.exec_module

        def exec_module(module):
            exec0(module)
            try:
                _patch(module)
            except ImportError as e:  # a process without torch (e.g. the ROS node) can't train anyway
                print(f"[sac_fix] not applied in {sys.executable}: {e}", flush=True)
        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("AIC_SAC_FIX") == "paper":
    sys.meta_path.insert(0, _Hook())

# chain the system sitecustomize (shadowed by this file)
_sys = "/usr/lib/python3.12/sitecustomize.py"
if os.path.exists(_sys) and os.path.realpath(_sys) != os.path.realpath(__file__):
    try:
        _s = importlib.util.spec_from_file_location("_system_sitecustomize", _sys)
        _s.loader.exec_module(importlib.util.module_from_spec(_s))
    except Exception:
        pass
