#!/usr/bin/env python3
"""Run the pre-registered SAC ablation grid (README.md, Pre-registrations 2026-11-21): variants a-e then f1, f2, seeds 0-9, 300
episodes each, CPU only at nice 19, 2 threads per run. While the fixed-entropy DSRL run (logs/dsrl_b1.5_rec_ent.log)
is still going: at most 2 runs, pinned to CPUs 6,7,14,15 (2 physical cores), so the sims keep 12 logical CPUs
(changed 2026-11-21 20:55 from 4 unpinned runs, which slowed the training rounds from ~23 to ~34 min); 10 unpinned after
it ends. dsrl/ablation/mem_guard.sh may lower the cap (file CAPFILE) and kill a run under memory pressure: a run
that exits without a complete CSV is deferred and restarted only after the DSRL run and its eval end. Ablation runs already running when the grid starts (e.g. after a restart) are adopted, not restarted. Runs with a finished CSV (300 episodes) are skipped.
Stops starting new runs after STOP (Sunday 10:00) and reports what was cut.
    setsid nohup python3 dsrl/ablation/run_grid.py > logs/ablation_grid.log 2>&1 &
"""
import csv, os, re, subprocess, time
from datetime import datetime
from pathlib import Path
AIC_ROOT = Path(os.environ.get("AIC_ROOT", Path(__file__).resolve().parents[4]))
LOGS_DIR = Path(os.environ.get("LOGS_DIR", AIC_ROOT / "logs"))
HOME = Path.home(); HERE = Path(__file__).resolve().parent
PY = AIC_ROOT / "external/lerobot/.venv/bin/python"
RUNLOG = LOGS_DIR / "dsrl_b1.5_rec_ent.log"
LOGS = LOGS_DIR / "ablation"; LOGS.mkdir(parents=True, exist_ok=True)
STOP = datetime(2026, 11, 22, 10, 0)
jobs = [(v, s) for v in ("a", "b", "c", "d", "e") for s in range(10)] + [(v, s) for v in ("f1", "f2") for s in range(10)]
jobs.sort(key=lambda j: (0 if j[0] in "abcde" else 1, j[1], j[0]))  # interleave seeds so partial grids stay balanced

def done(v, s):
    p = HERE / "results" / f"{v}_s{s}.csv"
    return p.exists() and any(r["episode"] == "300" for r in csv.DictReader(open(p)))

def say(m): print(f"{datetime.now():%F %T} {m}", flush=True)
PIN = "6,7,14,15"
CAPFILE = Path("/tmp/eee598_ablation_cap")
deferred = []
class Adopted:  # a run started by an earlier grid process
    def __init__(self, pid): self.pid, self.returncode = pid, None
    def poll(self): return None if Path(f"/proc/{self.pid}").exists() else 0
running = {}
for pid in map(int, subprocess.run(["pgrep", "-f", "sac_ablation.py run"], capture_output=True, text=True).stdout.split()):
    m = re.search(r"--variant (\S+) --seed (\d+)", Path(f"/proc/{pid}/cmdline").read_text().replace("\0", " "))
    if m: running[(m[1], int(m[2]))] = Adopted(pid)
queue = [j for j in jobs if not done(*j) and j not in running]
say(f"adopted {sorted(running)}")
say(f"{len(queue)} runs to do")
while queue or running or deferred:
    for j, p in list(running.items()):
        if p.poll() is not None:
            say(f"finished {j} exit {p.returncode}"); del running[j]
            if not done(*j):
                deferred.append(j); say(f"{j} incomplete: deferred until the DSRL run ends")
    ent_done = RUNLOG.exists() and ("ent all done" in RUNLOG.read_text() or "HARD STOP" in RUNLOG.read_text())
    cap = 10 if ent_done else 2
    if not ent_done and CAPFILE.exists():
        cap = min(cap, int(CAPFILE.read_text()))
    if ent_done and deferred:
        queue = deferred + queue; deferred = []
    while queue and len(running) < cap:
        if datetime.now() >= STOP:
            say(f"STOP reached: not started {queue}"); queue = []; break
        v, s = queue.pop(0)
        cmd = ["nice", "-n", "19", str(PY), str(HERE / "sac_ablation.py"), "run", "--variant", v, "--seed", str(s),
               "--episodes", "300", "--threads", "2"]
        if not ent_done:
            cmd = ["taskset", "-c", PIN] + cmd
        running[(v, s)] = subprocess.Popen(cmd, cwd=AIC_ROOT / "policy",
                                           stdout=open(LOGS / f"{v}_s{s}.log", "w"), stderr=subprocess.STDOUT)
        say(f"started {(v, s)} (cap {cap})")
    time.sleep(30)
say("grid done")
