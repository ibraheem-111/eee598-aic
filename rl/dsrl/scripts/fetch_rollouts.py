#!/usr/bin/env python3
"""Download the recorded X-VLA rollouts (muhammad-ibraheem/aic-recap-rollouts) without the camera images.

The dataset is 19 tar files (~600 MB each, 20 episodes per tar), almost all JPEGs. This streams each tar and
keeps only the small per-episode logs (rl_steps.json, data.npz, meta.json, rl_commands.npz): ~15 MB in total.

    python scripts/fetch_rollouts.py --out ~/aic_data/rollouts                 # all 19 tars, logs only
    python scripts/fetch_rollouts.py --out ~/aic_data/rollouts --tars aa ab    # some tars
    python scripts/fetch_rollouts.py --out ~/aic_data/frames --tars af \\
        --frames-for 20261115_203543_smolvla_rl_sfp_port_1                      # camera JPEGs of named episodes

Tars that already have a `.done` marker in --out are skipped, so an interrupted run resumes.
"""

import argparse
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_url

REPO = "muhammad-ibraheem/aic-recap-rollouts"
TARS = [f"a{c}" for c in "abcdefghijklmnopqrs"]
IMAGES = (".jpg", ".jpeg", ".png", ".mp4")


def stream(name, out, frames_for):
    url = hf_hub_url(REPO, f"rollouts_{name}.tar", repo_type="dataset")
    kept = 0
    with urllib.request.urlopen(url) as r, tarfile.open(fileobj=r, mode="r|") as tf:
        for m in tf:
            if not m.isfile() or ".." in m.name or m.name.startswith("/"):
                continue
            is_img = m.name.lower().endswith(IMAGES)
            want = (is_img and any(f"/{e}/" in m.name for e in frames_for)) if frames_for else not is_img
            if want:
                tf.extract(m, out, filter="data")
                kept += 1
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tars", nargs="+", default=TARS, help="tar suffixes, e.g. aa ab (default: all 19)")
    ap.add_argument("--frames-for", nargs="+", default=[], help="episode folder names: extract only their JPEGs")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.tars:
        done = a.out / f".done_{name}{'_frames' if a.frames_for else ''}"
        if done.exists():
            print(name, "already done")
            continue
        print(name, "kept", stream(name, a.out, a.frames_for), "files", flush=True)
        done.touch()


if __name__ == "__main__":
    main()
