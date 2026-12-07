#!/usr/bin/env python3
"""One captioned MP4 per board from a video/record_video.sh run: observer views (overview, side) above the three
wrist cameras, using Ibraheem's scripts/make_video.py (imported, not changed). The caption is ours: policy name,
board, task, time, and the outcome as the scorer sees it (correct port / WRONG port / no insertion, official score).
Set CLIP_BOARD (e.g. "eval board 6") when every trial of the run is the same board: the caption then reads
"<CLIP_BOARD>, recording <n> of <N>" instead of "board <n>" (file names unchanged). LeRobot venv:
    $AIC_ROOT/external/lerobot/.venv/bin/python video/make_clip.py <run dir> <mp4 dir>
"""
import json
import os
import sys
from pathlib import Path
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))

import numpy as np
import yaml

sys.path.insert(0, str(AIC_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reward_analysis"))
import make_video as mv  # noqa: E402
from reward_features import insertion_kind  # noqa: E402

LABEL = {"xvla-aic-v4": "X-VLA base (v4)", "xvla-recap-v2": "Recap v2", "xvla-recap-fixed-ckpt": "Recap, fixed labels",
         "dsrl-xvla-b1.5-nov15": "DSRL ±1.5 (Nov 15 agent)"}


def scorer_kind(trial):
    """Outcome from the scorer's own tier-3 message (meta.json can miss the insertion event)."""
    m = trial["tier_3"]["message"]
    return "correct" if "insertion successful" in m else "wrong" if "Incorrect Port" in m else None


def frames(d, observer, name, board, score, kind):
    meta = json.loads((d / "meta.json").read_text())
    outcome = {"correct": "CORRECT-PORT INSERTION", "wrong": "WRONG-PORT INSERTION"}.get(kind, "no insertion")
    t = np.load(d / "data.npz")["sim_t"]
    for i in range(meta["frames"]):
        wrist = mv.fit(np.hstack([mv.label(mv.cv2.imread(str(d / c / f"{i:06d}.jpg")), c.split("_")[0])
                                  for c in mv.CAMERAS]))
        rows = [wrist]
        o = observer.row(t[i]) if observer else None
        if o is not None:
            rows.insert(0, o)
        yield mv.caption(np.vstack(rows), [f"{name}  |  {board}  |  {meta['prompt']}",
                                           f"t = {t[i] - t[0]:5.1f} s   |   {outcome}   |   official score {score:.1f}"]), meta["fps"]


def main():
    run, media = Path(sys.argv[1]), Path(sys.argv[2])
    media.mkdir(parents=True, exist_ok=True)
    pol = run.name
    name = LABEL.get(pol, pol.replace("dsrl-xvla-b", "DSRL ±").replace("-s", ", seed "))
    name = name.replace("±", "+/-")   # OpenCV's Hershey font has no "±"
    y = yaml.safe_load((run / "results/scoring.yaml").read_text())
    trials = sorted((t for t in y if t.startswith("trial_")), key=lambda t: int(t.split("_")[1]))
    eps = sorted(p for p in (run / "episodes").iterdir() if (p / "meta.json").exists())
    cfg = yaml.safe_load((run / "config.yaml").read_text())["trials"]
    observer = mv.Observer(run / "observer") if (run / "observer").exists() else None
    for t, ep in zip(trials, eps):
        task = json.loads((ep / "meta.json").read_text())["task"]
        want = cfg[t]["tasks"]["task_1"]
        assert (task["target_module_name"], task["port_name"]) == (want["target_module_name"], want["port_name"]), (t, ep)
        board = int(t.split("_")[1])
        score = sum(float(y[t][k]["score"]) for k in ("tier_1", "tier_2", "tier_3"))
        out = media / f"{pol}_b{board:02d}.mp4"
        w = mv.Writer(out)
        where = f"{os.environ['CLIP_BOARD']}, recording {board} of {len(trials)}" if os.environ.get("CLIP_BOARD") \
            else f"board {board}"
        kind = scorer_kind(y[t])
        if kind != insertion_kind(json.loads((ep / "meta.json").read_text())):
            print(f"{t}: meta.json says {insertion_kind(json.loads((ep / 'meta.json').read_text()))}, scorer says {kind}; caption uses the scorer")
        for f, fps in frames(ep, observer, name, where, score, kind):
            w.write(f, fps)
        w.close()
        print(f"{out.name}: {kind or 'none'}, score {score:.1f}")


if __name__ == "__main__":
    main()
