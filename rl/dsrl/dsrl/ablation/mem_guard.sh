#!/usr/bin/env bash
# Memory guard for the ablation grid while the fixed-entropy DSRL run (and its eval) is going (2026-11-21).
# Every 20 s: if MemAvailable < 3 GiB or memory pressure "some avg60" > 10, kill the most recently started ablation
# run and lower the grid's cap by one (/tmp/eee598_ablation_cap), so the freed memory is not refilled. The grid
# defers the killed run until the DSRL run ends. After a kill, wait 120 s before acting again. Kills nothing else.
# Exits when the DSRL run's log says it is done.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
LOG=$LOGS_DIR/dsrl_b1.5_rec_ent.log; CAP=/tmp/eee598_ablation_cap
while ! grep -qE "ent all done|HARD STOP" "$LOG"; do
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  p=$(awk '/^some/{split($3,x,"="); print x[2]}' /proc/pressure/memory)
  if [ "$a" -lt 3072 ] || awk -v p="$p" 'BEGIN{exit !(p > 10)}'; then
    pid=$(pgrep -n -f "venv/bin/python [^ ]*sac_ablation.py run")
    if [ -n "$pid" ]; then
      job=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -o 'variant [a-z0-9]* --seed [0-9]*')
      n=$(pgrep -fc "venv/bin/python [^ ]*sac_ablation.py run"); c=$(cat $CAP 2>/dev/null || echo 2); m=$(( n - 1 )); [ $m -gt $c ] && m=$c; echo $m > $CAP
      kill -TERM "$pid"; sleep 5; kill -KILL "$pid" 2>/dev/null
      echo "$(date '+%F %T') MemAvailable ${a} MiB, pressure avg60 ${p}: killed ablation run '$job' (pid $pid), cap now $(cat $CAP)"
      sleep 120
    fi
  fi
  sleep 20
done
rm -f $CAP; echo "$(date '+%F %T') DSRL run done, guard exits"
