#!/usr/bin/env bash
# GPU queue after the DSRL ±1.5 run (2026-11-19..20). Waits for the GPU lock that dsrl/run_b15.sh holds.
#   setsid nohup sg docker -c "flock $GPU_LOCK pipeline/after_b15.sh" > logs/after_b15.log 2>&1 &
# R: reproduction of Ibraheem's results table (recap_repro/PREREG.md): retrain Recap v1 (his recipe: aic-recap-v1,
#    20k steps from xvla-aic-v4) with seeds 1-3, then one eval batch, 12 boards x 3 each: v4, his recap-v1, the 3
#    retrained seeds, his residual SAC agent (Nov 12) and his X-VLA with the port estimate in its state.
# D: DSRL ±1.5 with the recommended reward, 6 seeds (dsrl/PREREG_rec.md, dsrl/run_rec.sh).
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
HERE="$(cd "$(dirname "$0")/.." && pwd)"; LOGS="$LOGS_DIR"
AIC="$AIC_ROOT"; CLEAN="$DSRL/bin/aic-clean"; STEPS=20000
say() { echo "$(date '+%F %T') $*"; }
grep -q "b1.5 all done" "$LOGS/dsrl_b1.5.log" || say "warning: ±1.5 log has no 'b1.5 all done'; going on"

say "R1: retrain Recap v1, seeds 1-3"
ok=()
for s in 1 2 3; do
  name="xvla-recap-v1-repro-s$s"
  if [ ! -f "$AIC/outputs/train/$name/checkpoints/last/pretrained_model/model.safetensors" ]; then
    rm -rf "$AIC/outputs/train/$name"
    ( cd "$AIC" && SEED=$s XVLA_BASE="$AIC/outputs/train/xvla-aic-v4" "$CLEAN" "$HERE/recap_repro/train_xvla_seed.sh" \
        "$name" "$BASE/aic_data/hf/aic-recap-v1" "$STEPS" ) > "$LOGS/train_$name.log" 2>&1
    say "  train $name exit $? ($(grep -oE 'step:[0-9.]+K?' "$LOGS/train_$name.log" | tail -n1))"
  else say "  $name already trained"; fi
  if [ -f "$AIC/outputs/train/$name/checkpoints/last/pretrained_model/model.safetensors" ]; then
    ln -sfn "$AIC/outputs/train/$name/checkpoints/last/pretrained_model" "$AIC/outputs/train/$name-ckpt"; ok+=("$name-ckpt")
  else say "  $name has no checkpoint, not evaluated"; fi
done
say "R2: eval batch (eval_s100_n12_repro.yaml, sha256 $(sha256sum "$HERE/eval/eval_s100_n12_repro.yaml" | cut -c1-16))"
"$HERE/eval/run_eval.sh" 3 3 "$HERE/eval/eval_s100_n12_repro.yaml" xvla-aic-v4 xvla-recap-v1 "${ok[@]}" \
  residual-xvla-nov12 xvla-port-v4 > "$LOGS/eval_s100_repro.log" 2>&1
grep -E "attempt|skipped" "$LOGS/eval_s100_repro.log"

say "D: DSRL ±1.5 with the recommended reward"
"$HERE/dsrl/run_rec.sh" > "$LOGS/dsrl_b1.5_rec.log" 2>&1; say "  exit $?: $(tail -n1 "$LOGS/dsrl_b1.5_rec.log")"
say "after_b15 queue done"
