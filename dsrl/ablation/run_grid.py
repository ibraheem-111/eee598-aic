#!/usr/bin/env python3
"""Run the pre-registered SAC ablation grid (docs/STATUS.md 2026-11-21): variants a-e then f1, f2, seeds 0-9, 300
episodes each, CPU only at nice 19, 2 threads per run. At most 4 runs in parallel while the fixed-entropy DSRL run
(logs/dsrl_b1.5_rec_ent.log) is still going, 10 after it ends. Runs with a finished CSV (300 episodes) are skipped.
Stops starting new runs after STOP (Sunday 10:00) and reports what was cut.
    setsid nohup python3 dsrl/ablation/run_grid.py > logs/ablation_grid.log 2>&1 &
"""
import csv, subprocess, time
from datetime import datetime
from pathlib import Path
HOME = Path.home(); HERE = Path(__file__).resolve().parent
PY = HOME / "eee598-aic/external/lerobot/.venv/bin/python"
RUNLOG = HOME / "excavation/src/EEE598_RL/logs/dsrl_b1.5_rec_ent.log"
LOGS = HOME / "excavation/src/EEE598_RL/logs/ablation"; LOGS.mkdir(parents=True, exist_ok=True)
STOP = datetime(2026, 11, 22, 10, 0)
jobs = [(v, s) for v in ("a", "b", "c", "d", "e") for s in range(10)] + [(v, s) for v in ("f1", "f2") for s in range(10)]
jobs.sort(key=lambda j: (0 if j[0] in "abcde" else 1, j[1], j[0]))  # interleave seeds so partial grids stay balanced

def done(v, s):
    p = HERE / "results" / f"{v}_s{s}.csv"
    return p.exists() and any(r["episode"] == "300" for r in csv.DictReader(open(p)))

def say(m): print(f"{datetime.now():%F %T} {m}", flush=True)
running = {}
queue = [j for j in jobs if not done(*j)]
say(f"{len(queue)} runs to do")
while queue or running:
    for j, p in list(running.items()):
        if p.poll() is not None:
            say(f"finished {j} exit {p.returncode}"); del running[j]
    ent_done = RUNLOG.exists() and ("ent all done" in RUNLOG.read_text() or "HARD STOP" in RUNLOG.read_text())
    cap = 10 if ent_done else 4
    while queue and len(running) < cap:
        if datetime.now() >= STOP:
            say(f"STOP reached: not started {queue}"); queue = []; break
        v, s = queue.pop(0)
        cmd = ["nice", "-n", "19", str(PY), str(HERE / "sac_ablation.py"), "run", "--variant", v, "--seed", str(s),
               "--episodes", "300", "--threads", "2"]
        running[(v, s)] = subprocess.Popen(cmd, cwd=HOME / "eee598-aic/policy",
                                           stdout=open(LOGS / f"{v}_s{s}.log", "w"), stderr=subprocess.STDOUT)
        say(f"started {(v, s)} (cap {cap})")
    time.sleep(30)
say("grid done")
