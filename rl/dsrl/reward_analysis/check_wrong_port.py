#!/usr/bin/env python3
"""Check three wrong-port insertions: instruction target vs insertion event vs final plug position (ground-truth TF),
plus the three wrist-camera frames at the insertion moment.

    python reward_analysis/check_wrong_port.py --rollouts <rollout dir> --frames <dir with the episodes' jpgs> EP_DIR...
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
CAMS = ["left_camera", "center_camera", "right_camera"]
PORT_SPACING_MM = 1000 * (0.01295 - -0.01025)  # sfp_port_0_link.x - sfp_port_1_link.x (NIC Card Mount SDF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("episodes", nargs="+")
    a = ap.parse_args()
    rows = []
    fig, axs = plt.subplots(len(a.episodes), 3, figsize=(9, 2.9 * len(a.episodes)))
    for i, rel in enumerate(a.episodes):
        d = a.rollouts / rel
        meta = json.loads((d / "meta.json").read_text())
        steps = json.loads((d / "rl_steps.json").read_text())["steps"]
        z = np.load(d / "data.npz")
        last = np.asarray(steps[-1]["priv"])
        rel_v = 1000 * (last[0:3] - last[3:6])           # plug - target port, base_link, mm
        k = int(np.argmin(np.abs(z["sim_t"] - steps[-1]["sim_t"])))
        k = min(k, meta["frames"] - 1)
        t = meta["task"]
        rows.append({"episode": rel, "prompt": meta["prompt"],
                     "task_target": f"{t['target_module_name']}/{t['port_name']}",
                     "insertion_event": meta["insertion_events"][0],
                     "plug_minus_target_mm": np.round(rel_v, 1).tolist(),
                     "lateral_mm": round(float(np.hypot(*rel_v[:2])), 1), "axial_mm": round(float(rel_v[2]), 1),
                     "sdf_port_spacing_mm": round(PORT_SPACING_MM, 1), "frame": k,
                     "terminal_reward_current": steps[-1]["reward"]})
        for j, c in enumerate(CAMS):
            ax = axs[i, j]
            ax.imshow(Image.open(a.frames / rel / c / f"{k:06d}.jpg"))
            ax.set_xticks([]), ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"target {t['port_name']}\nevent {meta['insertion_events'][0].split('/')[-1]}",
                              fontsize=8)
            if i == 0:
                ax.set_title(c.replace("_", " "), fontsize=9)
    fig.suptitle("Wrong-port insertions: wrist cameras at the insertion frame", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "wrong_port_frames.png", dpi=130)
    (OUT / "wrong_port_check.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
