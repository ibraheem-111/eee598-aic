#!/usr/bin/env python3
"""Single-policy slide clips (team deck slides 22 and 23) from existing video recordings; no new simulation.

Layout and header bar as Ibraheem's docs/media clips (scripts/make_video.py helpers, imported, not changed): the
observer views (overview, side) above the left / center / right wrist cameras, header "policy | board | task" and
"t = | outcome | official score". Differences from video/make_clip.py:
  * real time: frames are placed by their sim time on a 10 fps grid (the recorder drops frames under load, so
    one-frame-per-0.1 s playback runs fast; the DSRL board-6 episode is 28.5 s of sim time in 218 frames);
  * trimmed to start 1.0 s before the TCP first moves (> 2 mm from its start; the recording starts ~0.3 s before
    that, so the first frame is held to make up the rest) and to end 3.0 s after the episode's last frame
    (insertion or time-out; the recording stops there, so the last frame is held);
  * the last 2 s carry a small outcome / official-score label; with --port-overlay the held end also marks the
    target port on the overview pane, projected from the episode's final TF, with the measured lateral offset.
Encoding: H.264, yuv420p, 1280 px wide, CRF 23, preset veryfast, +faststart, no audio. Also writes a PNG of the
final clip frame.
    $AIC_ROOT/external/lerobot/.venv/bin/python video/slide_clips.py   # → deliverables/videos/
"""
import os
import json
import math
import subprocess
import sys
from pathlib import Path
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[3]))
RUNS_DIR = Path(os.environ.get("RUNS_DIR", AIC_ROOT / "outputs/runs"))

import numpy as np
import yaml

sys.path.insert(0, str(AIC_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reward_analysis"))
import make_video as mv  # noqa: E402
from reward_features import ENTRANCE_DEPTH, geometry  # noqa: E402

cv2 = mv.cv2
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "deliverables/videos"
V = RUNS_DIR / "videos"
FPS, PRE, POST, LABEL_S, MOVE_M = 10, 1.0, 3.0, 2.0, 0.002
# observer_cameras.py (Ibraheem): overview camera eye / look-at in the world frame, 960x540, hfov 1.15 rad;
# robot base_link at (-0.2, 0.2, 1.14), yaw pi (checked: the projected TCP and port land on the gripper and port)
EYE, LOOK, CW, CH, HFOV = np.array((1.05, 0.35, 1.95)), np.array((0.0, -0.05, 1.32)), 960, 540, 1.15
BASE = np.array((-0.2, 0.2, 1.14))

CLIPS = [
    dict(out="slide22_base_board6", run=V / "board6_base3/xvla-aic-v4", trial=2,
         policy="X-VLA base (v4)", board="eval board 6, recording 2 of 3"),
    dict(out="slide22_dsrl_seed2_board6", run=V / "board6/dsrl-xvla-b1.5-rec-s2", trial=2,
         policy="DSRL +/-1.5 rec. reward, seed 2", board="eval board 6, rec. 2 of 3"),
    dict(out="slide23_base_sideways_miss", run=V / "eval_s100_n12/xvla-aic-v4", trial=4,
         policy="X-VLA base (v4)", board="eval board 4, video recording", port_overlay=True),
]


def to_world(p):
    return BASE + np.array((-p[0], -p[1], p[2]))


def project(pw):
    d = LOOK - EYE
    yaw, pitch = math.atan2(d[1], d[0]), math.atan2(-d[2], math.hypot(d[0], d[1]))
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    c = R.T @ (pw - EYE)                       # camera link: x forward, y left, z up
    f = (CW / 2) / math.tan(HFOV / 2)
    return CW / 2 - f * c[1] / c[0], CH / 2 - f * c[2] / c[0]


def box(img, lines, x, y, scale=0.62, pad=8):
    """White text on a dark translucent box, top-left at (x, y); y < 0 anchors from the bottom."""
    sz = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0] for t in lines]
    w, lh = max(s[0] for s in sz) + 2 * pad, int(26 * scale / 0.62)
    h = lh * len(lines) + pad
    if y < 0:
        y = img.shape[0] + y - h
    if x < 0:
        x = img.shape[1] + x - w
    roi = img[y:y + h, x:x + w]
    img[y:y + h, x:x + w] = (0.25 * roi).astype(np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x + pad, y + lh * (i + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1,
                    cv2.LINE_AA)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = []
    for c in CLIPS:
        run = c["run"]
        y = yaml.safe_load((run / "results/scoring.yaml").read_text())
        tr = y[f"trial_{c['trial']}"]
        score = sum(float(tr[k]["score"]) for k in ("tier_1", "tier_2", "tier_3"))
        msg = tr["tier_3"]["message"]
        kind = "correct" if "insertion successful" in msg else "wrong" if "Incorrect Port" in msg else None
        outcome = {"correct": "CORRECT-PORT INSERTION", "wrong": "WRONG-PORT INSERTION"}.get(kind, "no insertion")
        ep = sorted(p for p in (run / "episodes").iterdir() if (p / "meta.json").exists())[c["trial"] - 1]
        meta = json.loads((ep / "meta.json").read_text())
        want = yaml.safe_load((run / "config.yaml").read_text())["trials"][f"trial_{c['trial']}"]["tasks"]["task_1"]
        assert (meta["task"]["target_module_name"], meta["task"]["port_name"]) == \
            (want["target_module_name"], want["port_name"]), ep
        data = np.load(ep / "data.npz")
        t = data["sim_t"] - data["sim_t"][0]
        pos = data["state"][:, :3]
        i_move = int(np.argmax(np.linalg.norm(pos - pos[0], axis=1) > MOVE_M))
        hold0 = PRE - t[i_move]                   # seconds the first frame is held
        T = float(t[-1])
        n = int(round((hold0 + T + POST) * FPS)) + 1
        observer = mv.Observer(run / "observer")
        steps = json.loads((ep / "rl_steps.json").read_text())
        last = steps["steps"][-1]
        dist, lat, ax, _, _ = geometry(last["priv"])
        depth = ax - ENTRANCE_DEPTH[meta["task"]["port_type"]]
        tcp = np.array(last["tcp_pose"][:3])
        port_px = project(to_world(tcp + np.array(last["priv"][3:6])))
        plug_px = project(to_world(tcp + np.array(last["priv"][0:3])))
        end_label = [("Correct-port insertion" if kind == "correct" else "Wrong-port insertion" if kind == "wrong"
                      else "No insertion") + f", official score {score:.1f}"]
        overlay = f"stopped at the port's depth, {1000 * lat:.0f} mm to the side"

        def frame(k):
            tau = k / FPS
            s = min(max(tau - hold0, 0.0), T)
            i = int(np.searchsorted(t, s + 1e-6, side="right") - 1)
            ending = tau - hold0 > T + 1e-6
            views = []
            for name, (stamps, files) in observer.views.items():
                j = int(np.clip(np.searchsorted(stamps, int(data["sim_t"][i] * 1e9)), 0, len(files) - 1))
                img = cv2.imread(str(files[j]))
                if c.get("port_overlay") and ending and name == "overview":
                    u, v = (int(round(a)) for a in port_px)
                    pu, pv = (int(round(a)) for a in plug_px)
                    cv2.line(img, (pu, pv), (u, v), (0, 215, 255), 2, cv2.LINE_AA)
                    cv2.circle(img, (u, v), 16, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.circle(img, (u, v), 16, (0, 215, 255), 3, cv2.LINE_AA)
                    cv2.putText(img, "target port", (u + 22, v + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4,
                                cv2.LINE_AA)
                    cv2.putText(img, "target port", (u + 22, v + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 215, 255), 2, cv2.LINE_AA)
                    box(img, [overlay], 12, -12, scale=0.85)
                views.append(mv.label(img, name))
            rows = [mv.fit(np.hstack(views)),
                    mv.fit(np.hstack([mv.label(cv2.imread(str(ep / cam / f"{i:06d}.jpg")), cam.split("_")[0])
                                      for cam in mv.CAMERAS]))]
            img = np.vstack(rows)
            if tau > (n - 1) / FPS - LABEL_S + 1e-6:
                box(img, end_label, -10, -10, scale=0.7)
            return mv.caption(img, [f"{c['policy']}  |  {c['board']}  |  {meta['prompt']}",
                                    f"t = {t[i]:5.1f} s   |   {outcome}   |   official score {score:.1f}"])

        mp4, png = OUT / f"{c['out']}.mp4", OUT / f"{c['out']}.png"
        first = frame(0)
        h, w = first.shape[:2]
        ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                               "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an",
                               "-vf", "scale=1280:-2:flags=lanczos", "-c:v", "libx264", "-preset", "veryfast",
                               "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)],
                              stdin=subprocess.PIPE)
        for k in range(n):
            f = first if k == 0 else frame(k)
            ff.stdin.write(f.tobytes())
        ff.stdin.close()
        assert ff.wait() == 0, mp4
        cv2.imwrite(str(png), cv2.resize(f, (1280, round(h * 1280 / w / 2) * 2), interpolation=cv2.INTER_LANCZOS4))
        r = dict(clip=c["out"], episode=str(ep.relative_to(V)), trial=c["trial"], outcome=kind or "none",
                 score=round(score, 1), motion_start_s=round(float(t[i_move]), 2), episode_s=round(T, 2),
                 clip_s=round((n - 1) / FPS, 1), frames=n, lateral_mm=round(1000 * lat, 1),
                 depth_above_entrance_mm=round(1000 * depth, 1), d_final_mm=round(1000 * dist, 1),
                 safety_stop=steps["summary"].get("safety_stop"), port_px=[round(a) for a in port_px],
                 plug_px=[round(a) for a in plug_px])
        report.append(r)
        print(json.dumps(r))
    (OUT / "clips.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
