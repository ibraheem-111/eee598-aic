#!/usr/bin/env python3
"""Check that RunRecReward's online reward composition equals the offline recommended return
(reward_features.episode_features) on recorded eval episodes, minus the jerk bonus (not used online).
Force time and path length are taken from the offline rows, so this checks the composition, not the sensors.
    .venv/bin/python dsrl/check_rec_reward.py <episode dirs root>"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reward_analysis"))
import reward_features as rf  # noqa: E402

eps = sorted(p.parent for p in Path(sys.argv[1]).rglob("rl_steps.json"))
err = []
for d in eps:
    ep = rf.load_episode(d)
    rows, epi = rf.episode_features(ep)
    pt, d0, kind = epi["port_type"], epi["d0"], rf.insertion_kind(ep["meta"])
    prev, hit, cum, ret = None, False, 0.0, 0.0
    for k, (s, r) in enumerate(zip(ep["steps"], rows)):
        last = k == len(rows) - 1
        cum += r["force_over_s"]
        rew, hit = rf.chunk_reward(prev, s["priv"], d0, pt, kind if last else None, cum, hit)
        if last and rf.tier3_potential(s["priv"], d0, pt, kind) > 0:
            rew += epi["bonus_duration"] + epi["bonus_efficiency"]
        prev = s["priv"]; ret += rew
    err.append(ret - (epi["return_recommended"] - epi["bonus_jerk"]))
err = np.abs(err)
print(f"{len(err)} episodes, max |online - offline| = {err.max():.2e}")
sys.exit(0 if err.max() < 1e-6 else 1)
