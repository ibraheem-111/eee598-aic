#!/usr/bin/env bash
# DSRL ±1.5, recommended reward, DSRL paper entropy setting (dsrl/sac_fix/), 3 seeds; pre-registered in README.md, Pre-registrations
# (2026-11-21). Smoke test (2 boards, seed 30599): both episodes with the recommended reward AND the server must log
# the patch; then 3 seeds in parallel (AIC_ENV 0-2), then one eval batch (dsrl/eval_plan_dsrl_b1.5_rec_ent.sh).
# Hard stop: the whole run is killed at Sunday 2026-11-22 13:30 (presentation prep cut-off 14:00).
#   setsid nohup sg docker -c "flock $GPU_LOCK dsrl/run_ent.sh" > logs/dsrl_b1.5_rec_ent.log 2>&1 &
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
HERE="$(cd "$(dirname "$0")/.." && pwd)"; AIC="$AIC_ROOT"; LOGS="$LOGS_DIR"
say() { echo "$(date '+%F %T') $*"; }
left=$(( $(date -d '2026-11-22 13:30' +%s) - $(date +%s) )); [ "$left" -gt 0 ] || { say "past the cut-off, not started"; exit 1; }
export SAC_FIX=paper
S="$AIC/outputs/rl/dsrl_ent_smoke"; rm -rf "$S"
( export AIC_SAC_FIX=paper PYTHONPATH="$HERE/dsrl/sac_fix"
  cd "$AIC" && AIC_ENV=0 RL_MODE=noise RL_NOISE_BOUND=1.5 RL_PORT_DETECTOR="$AIC_DATA/hf_models/aic-port-detector" \
    RL_POLICY=aic_dsrl.RunRecReward "$DSRL/bin/aic-clean" "$HERE/dsrl/rl_train_bound.sh" \
    dsrl_ent_smoke outputs/train/xvla-aic-v4 1 2 30599 ) > "$LOGS/dsrl_ent_smoke.log" 2>&1
"$AIC/scripts/aic_env_stop.sh" 0 >/dev/null 2>&1
n=$(grep -c '"recommended"' "$S/agent/episodes.jsonl" 2>/dev/null || echo 0)
p=$(grep -c '\[sac_fix\] paper entropy setting' "$S"/round_*/server.log 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}')
say "smoke test: $n/2 recommended-reward episodes, patch logged $p time(s); $(grep -h sac_fix "$S"/round_*/server.log | head -1)"
{ [ "$n" -ge 2 ] && [ "$p" -ge 1 ]; } || { say "smoke test FAILED, run not started"; exit 1; }
rm -rf "$S"
left=$(( $(date -d '2026-11-22 13:30' +%s) - $(date +%s) ))
say "hard stop in $((left / 60)) min"
export BOUND=1.5 SEEDS=3 ROUNDS=15 TRIALS=20 SEED0=30500 REWARD=rec
timeout --signal=INT --kill-after=120 "$left" env IDX0=0 EVAL_REF=0 "$HERE/dsrl/run_dsrl.sh"
st=$?; [ "$st" = 124 ] && say "HARD STOP reached (13:30), run incomplete"
"$AIC/scripts/aic_env_stop.sh" 0 >/dev/null 2>&1; "$AIC/scripts/aic_env_stop.sh" 1 >/dev/null 2>&1; "$AIC/scripts/aic_env_stop.sh" 2 >/dev/null 2>&1
say "ent all done (exit $st)"
