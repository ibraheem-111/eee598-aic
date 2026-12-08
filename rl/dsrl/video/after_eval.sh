#!/usr/bin/env bash
# Video queue after the DSRL ±5 eval (2026-11-18). Waits for the GPU lock (dsrl/run_dsrl.sh holds it until its eval
# ends), rebuilds the eval table, then records the 12 eval boards with observer views for: the base X-VLA, the RL
# policy with the best mean eval score, and the best DSRL ±5 seed (if not the same), and makes side-by-side reels.
#   setsid nohup sg docker -c "flock $GPU_LOCK video/after_eval.sh" > logs/videos.log 2>&1 &
# Each recording is a new run on the same boards, not a replay of the eval episodes (X-VLA's sampling isn't seeded).
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
HERE="$(cd "$(dirname "$0")/.." && pwd)"; LABEL="${LABEL:-eval_s100_n12}"
say() { echo "$(date '+%F %T') $*"; }
cd "$HERE"
grep -q "dsrl done" "$LOGS_DIR/dsrl_b5.log" || say "warning: DSRL log has no 'dsrl done'; going on"
.venv/bin/python reward_analysis/eval_table.py --runs "$RUNS_DIR/eval_s100_n12" > "$LOGS_DIR/eval_table_videos.log" 2>&1
read -r best dsrl < <(.venv/bin/python - <<'PY'
import pandas as pd
d = pd.read_csv("reward_analysis/results/eval_s100_episodes.csv")
m = d.groupby("checkpoint").official_score.mean()
rl = m.drop("xvla-aic-v4", errors="ignore")
b5 = m[[c for c in m.index if c.startswith("dsrl-xvla-b5-")]]
print(rl.idxmax(), b5.idxmax() if len(b5) else "none")
PY
)
say "best RL policy by mean eval score: $best; best DSRL ±5 seed: $dsrl"
pols=(xvla-aic-v4 "$best"); [ "$dsrl" != none ] && [ "$dsrl" != "$best" ] && pols+=("$dsrl")
for p in "${pols[@]}"; do
  say "record $p"
  "$HERE/video/record_video.sh" "$LABEL" "$p" > "$LOGS_DIR/video_$p.log" 2>&1
  say "  exit $?: $(grep -E '^[a-z0-9.-]+: ' "$LOGS_DIR/video_$p.log" | head -n1)"
done
for p in "${pols[@]:1}"; do
  "$HERE/video/side_by_side.sh" "$LABEL" xvla-aic-v4 "$p" 2>&1 | tail -n2
done
say "videos done"
