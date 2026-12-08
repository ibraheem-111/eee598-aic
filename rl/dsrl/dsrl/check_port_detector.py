#!/usr/bin/env python3
"""Check the port detector + rebuilt cameras.json on recorded episodes: final camera estimate of the target port
(base_link) vs ground truth (tcp_pose + priv port-tcp from rl_steps.json). LeRobot venv:
    $AIC_ROOT/external/lerobot/.venv/bin/python dsrl/check_port_detector.py <detector dir> <episode dir>...
"""
import os
import json
import sys
from pathlib import Path
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))

import numpy as np
from PIL import Image

sys.path.insert(0, str(AIC_ROOT / "policy"))
from aic_smolvla import contract  # noqa: E402
from aic_smolvla.port_estimator import PortEstimator  # noqa: E402

pe = PortEstimator(sys.argv[1])
errs = []
for ep in map(Path, sys.argv[2:]):
    task = json.loads((ep / "meta.json").read_text())["task"]
    steps = json.loads((ep / "rl_steps.json").read_text())["steps"]
    gt = np.median([np.array(s["tcp_pose"][:3]) + np.array(s["priv"][3:6]) for s in steps], axis=0)
    state = np.load(ep / "data.npz")["state"]
    pe.reset()
    for i in range(0, len(state), 5):
        ims = [np.array(Image.open(ep / c / f"{i:06d}.jpg")) for c in contract.CAMERAS]
        pe.update(ims, task["target_module_name"], task["port_name"], state[i, :7])
    est = pe.estimate()
    e = np.nan if est is None else 1000 * np.linalg.norm(est - gt)
    errs.append(e)
    v = "" if est is None else np.round(1000 * (est - gt), 1)
    print(f"{ep.name}: {len(pe.points)} triangulated, error {e:.1f} mm, est - truth (base, mm) {v}")
print(f"median error {np.nanmedian(errs):.1f} mm over {np.sum(~np.isnan(errs))}/{len(errs)} episodes with an estimate")
