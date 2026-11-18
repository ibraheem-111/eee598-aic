#!/usr/bin/env bash
# DSRL ±1.5, 6 seeds (dsrl/PREREG_b1.5.md): two training batches of 3 parallel sims (s0-s2, s3-s5), then one eval
# of all 6 final agents on the 12 fixed boards x 3. The Nov 15 agent and v4 are already in the table.
#   setsid nohup sg docker -c "flock /tmp/eee598_gpu.lock dsrl/run_b15.sh" > logs/dsrl_b1.5.log 2>&1 &
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export BOUND=1.5 SEEDS=3 ROUNDS=15 TRIALS=20 SEED0=30500
IDX0=0 NO_EVAL=1 "$HERE/run_dsrl.sh"
IDX0=3 NO_EVAL=1 "$HERE/run_dsrl.sh"
# eval of all six (SKIP_TRAIN=1: no training, so no AIC_ENV beyond 0-2 is used)
IDX0=0 SEEDS=6 EVAL_REF=0 SKIP_TRAIN=1 "$HERE/run_dsrl.sh"
echo "$(date "+%F %T") b1.5 all done"
