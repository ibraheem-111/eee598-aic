#!/usr/bin/env bash
# Analysis after dsrl/run_ent.sh (queued on the same GPU lock, so it starts when the run ends or hits its hard stop).
# Computes, does not commit:  eval table, summary rows (pre-registered comparisons), SAC health incl. the new agents.
#   setsid nohup flock /tmp/eee598_gpu.lock pipeline/after_ent.sh > logs/after_ent.log 2>&1 &
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; cd "$HERE"
say() { echo "$(date '+%F %T') $*"; }
say "start; run log tail:"; tail -3 "$HOME/excavation/src/EEE598_RL/logs/dsrl_b1.5_rec_ent.log"
R="$HOME/excavation/src/EEE598_RL/runs/eval_s100_n12_ent"
if [ -d "$R" ]; then .venv/bin/python reward_analysis/eval_table.py --runs "$R" 2>&1 | tail -25; else say "no eval runs"; fi
.venv/bin/python reward_analysis/summary_methods.py 2>&1 | grep -E "skip|ent|entropy" | cut -c1-260
( cd "$HOME/eee598-aic/policy" && "$HOME/eee598-aic/external/lerobot/.venv/bin/python" "$HERE/dsrl/sac_health.py" 2>&1 | grep -E "rec-ent" )
say "after_ent done (results in reward_analysis/results, not committed)"
