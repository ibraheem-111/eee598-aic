#!/usr/bin/env bash
# Overnight GPU queue (2026-11-16): baseline eval retries -> DSRL noise sweep -> Recap with fixed labels (train,
# eval) -> label-only control (train, eval). Run under the GPU lock so it starts when the running eval batch ends:
#   setsid nohup sg docker -c "flock $GPU_LOCK pipeline/overnight.sh" > logs/overnight.log 2>&1 &
# Every stage logs to $LOGS_DIR/<stage>.log; a failed stage is reported and the queue goes on
# to the next one that doesn't depend on it.
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
HERE="$(cd "$(dirname "$0")/.." && pwd)"; LOGS="$LOGS_DIR"
AIC="$AIC_ROOT"; PY="$AIC/external/lerobot/.venv/bin/python"; CLEAN="$DSRL/bin/aic-clean"
CONFIG="$AIC/data/configs/eval_s100_n12.yaml"; STEPS="${STEPS:-20000}"
say() { echo "$(date '+%F %T') $*"; }

say "A: baseline eval, retry invalid jobs"
"$HERE/eval/run_eval.sh" 3 3 "$CONFIG" xvla-aic-v4 xvla-recap-v1 xvla-recap-v2 > "$LOGS/eval_s100_retry.log" 2>&1
grep -E "attempt|skipped" "$LOGS/eval_s100_retry.log"

say "B: noise sweep"
for ck in xvla-aic-v4 xvla-recap-v1; do
  "$PY" "$HERE/noise_sweep/noise_sweep.py" --ckpt "$AIC/outputs/train/$ck" --data "$BASE/aic_data/hf/aic-cheatcode-v4-xvla" \
    --out "$HERE/reward_analysis/results/noise_sweep_$ck.csv" > "$LOGS/noise_sweep_$ck.log" 2>&1
  say "  $ck exit $?"
done

train() {  # <name> <dataset dir>: Ibraheem's train_xvla.sh, unchanged, from xvla-aic-v4 (the recap-v1 recipe)
  local name=$1 data=$2
  if [ -f "$AIC/outputs/train/$name/checkpoints/last/pretrained_model/model.safetensors" ]; then say "  $name already trained"; return 0; fi
  ( cd "$AIC" && XVLA_BASE="$AIC/outputs/train/xvla-aic-v4" "$CLEAN" scripts/train_xvla.sh "$name" "$data" "$STEPS" ) \
    > "$LOGS/train_$name.log" 2>&1
  local st=$?
  ln -sfn "$AIC/outputs/train/$name/checkpoints/last/pretrained_model" "$AIC/outputs/train/$name-ckpt"
  say "  train $name exit $st ($(grep -oE 'step:[0-9.]+K?' "$LOGS/train_$name.log" | tail -n1))"
  return $st
}

say "C1: Recap with fixed labels (aic-recap-fixed), $STEPS steps"
if train xvla-recap-fixed "$BASE/aic_data/hf/aic-recap-fixed"; then
  "$HERE/eval/run_eval.sh" 3 3 "$CONFIG" xvla-recap-fixed-ckpt > "$LOGS/eval_s100_fixed.log" 2>&1
  grep -E "attempt|skipped" "$LOGS/eval_s100_fixed.log"
fi

say "C2: control, same data and recipe with the original labels (aic-recap-v2)"
if train xvla-recap-v2labels "$BASE/aic_data/hf/aic-recap-v2"; then
  "$HERE/eval/run_eval.sh" 3 3 "$CONFIG" xvla-recap-v2labels-ckpt > "$LOGS/eval_s100_v2labels.log" 2>&1
  grep -E "attempt|skipped" "$LOGS/eval_s100_v2labels.log"
fi
say "overnight queue done"
