#!/usr/bin/env python3
"""cameras.json for Ibraheem's port detector (HF muhammad-ibraheem/aic-port-detector ships only detector.pt).

PortEstimator reads {"tcp_to_optical": [4x4 per camera, contract.CAMERAS order]}. The mounts are fixed, so this is
exactly what scripts/train_port_detector.py's camera_rays() computes from any CheatCode recording's static TF.
Run in the LeRobot venv:
    $AIC_ROOT/external/lerobot/.venv/bin/python dsrl/make_cameras_json.py <detector dir> [<raw demos dir>]
"""
import os
import json
import sys
from pathlib import Path
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))

AIC = AIC_ROOT
sys.path[:0] = [str(AIC / "scripts"), str(AIC / "policy")]
from train_port_detector import camera_rays  # noqa: E402

out = Path(sys.argv[1])
raw = Path(sys.argv[2]) if len(sys.argv) > 2 else AIC / "data/demos/raw"
cams = camera_rays(raw)
(out / "cameras.json").write_text(json.dumps({"tcp_to_optical": [c.tolist() for c in cams]}, indent=1))
for c in cams:
    print(c.round(4))
