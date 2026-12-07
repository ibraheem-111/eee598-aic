#!/usr/bin/env bash
# DSRL ±1.5 with the recommended reward, 6 seeds (dsrl/PREREG_rec.md): a 2-board smoke test, two training batches of
# 3 parallel sims (s0-s2, s3-s5), then one eval batch (dsrl/eval_plan_dsrl_b1.5_rec.sh): v4, the 6 rec seeds and the
# 6 his-reward ±1.5 seeds, 12 boards x 3 each. Called by pipeline/after_b15.sh under the GPU lock.
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
HERE="$(cd "$(dirname "$0")/.." && pwd)"; AIC="$AIC_ROOT"; LOGS="$LOGS_DIR"
say() { echo "$(date '+%F %T') $*"; }
# smoke test: 1 round x 2 boards (seed 30599, not a training board), the new node must finish both episodes
S="$AIC/outputs/rl/dsrl_rec_smoke"; rm -rf "$S"
( cd "$AIC" && AIC_ENV=0 RL_MODE=noise RL_NOISE_BOUND=1.5 RL_PORT_DETECTOR="$AIC_DATA/hf_models/aic-port-detector" \
    RL_POLICY=aic_dsrl.RunRecReward "$DSRL/bin/aic-clean" "$HERE/dsrl/rl_train_bound.sh" \
    dsrl_rec_smoke outputs/train/xvla-aic-v4 1 2 30599 ) > "$LOGS/dsrl_rec_smoke.log" 2>&1
"$AIC/scripts/aic_env_stop.sh" 0 >/dev/null 2>&1
n=$(grep -c '"recommended"' "$S/agent/episodes.jsonl" 2>/dev/null || echo 0)
say "smoke test: $n/2 episodes with the recommended reward; $(tail -n1 "$S/agent/episodes.jsonl" 2>/dev/null | cut -c1-200)"
[ "$n" -ge 2 ] || { say "smoke test FAILED, rec run not started"; exit 1; }
rm -rf "$S"
export BOUND=1.5 SEEDS=3 ROUNDS=15 TRIALS=20 SEED0=30500 REWARD=rec
IDX0=0 NO_EVAL=1 "$HERE/dsrl/run_dsrl.sh"
IDX0=3 NO_EVAL=1 "$HERE/dsrl/run_dsrl.sh"
IDX0=0 SEEDS=6 EVAL_REF=0 SKIP_TRAIN=1 "$HERE/dsrl/run_dsrl.sh"
say "rec all done"
