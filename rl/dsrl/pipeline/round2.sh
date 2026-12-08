#!/usr/bin/env bash
# Recap round 2 (2026-11-17): train on aic-recap-fixed-r2 (round-1 data + 360 round-2 rollouts from the fixed-label
# model, fixed labels from one value function over all 740 rollouts), same recipe (20k steps from xvla-aic-v4,
# Ibraheem's train_xvla.sh unchanged), then eval on the 12 boards x 3.
#   setsid nohup sg docker -c "flock $GPU_LOCK pipeline/round2.sh" > logs/round2.log 2>&1 &
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
HERE="$(cd "$(dirname "$0")/.." && pwd)"; LOGS="$LOGS_DIR"
AIC="$AIC_ROOT"; CLEAN="$DSRL/bin/aic-clean"; CONFIG="$AIC/data/configs/eval_s100_n12.yaml"; STEPS="${STEPS:-20000}"
say() { echo "$(date '+%F %T') $*"; }
name=xvla-recap-fixed-r2
say "train $name"
( cd "$AIC" && XVLA_BASE="$AIC/outputs/train/xvla-aic-v4" "$CLEAN" scripts/train_xvla.sh "$name" "$BASE/aic_data/hf/aic-recap-fixed-r2" "$STEPS" ) \
  > "$LOGS/train_$name.log" 2>&1
st=$?; say "train exit $st"
[ $st -eq 0 ] || exit $st
ln -sfn "$AIC/outputs/train/$name/checkpoints/last/pretrained_model" "$AIC/outputs/train/$name-ckpt"
say "eval"
"$HERE/eval/run_eval.sh" 3 3 "$CONFIG" "$name-ckpt" > "$LOGS/eval_s100_fixed_r2.log" 2>&1
grep -E "attempt|skipped" "$LOGS/eval_s100_fixed_r2.log"
say "round2 done"
