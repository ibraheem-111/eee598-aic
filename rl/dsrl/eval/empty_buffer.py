#!/usr/bin/env python3
"""Write an empty replay buffer (buffer.npz, size 0) next to an agent.pt, for agents published without their buffer.

The agent loader in policy/aic_smolvla/rl_agent.py reads buffer.npz unconditionally; a deterministic evaluation
(AIC_RL_EVAL=1) never samples from it. Shapes follow rl_agent.py: o, o2 (obs_dim), p, p2 (PRIV_DIM = 7), a (act_dim),
r, d (1).
    python eval/empty_buffer.py <agent dir>
"""
import sys
from pathlib import Path

import numpy as np
import torch

d = Path(sys.argv[1])
ck = torch.load(d / "agent.pt", map_location="cpu", weights_only=False)
obs, act, priv = int(ck["obs_dim"]), int(ck["act_dim"]), 7
dims = {"o": obs, "p": priv, "a": act, "r": 1, "o2": obs, "p2": priv, "d": 1}
np.savez(d / "buffer.npz", size=0, ptr=0, **{k: np.zeros((0, n), np.float32) for k, n in dims.items()})
print(f"empty buffer.npz written in {d} (obs {obs}, act {act})")
