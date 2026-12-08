#!/usr/bin/env bash
# Sim videos of one policy on a fixed board set: wrist cameras + two third-person observer views.
#   video/record_video.sh <label> <policy> [config=eval_s100_n12.yaml]
# <policy>: a checkpoint in $AIC_ROOT/outputs/train/ (run as in the eval: zero residual), or a DSRL agent folder
# in $AIC_DATA/dsrl_agents/ (frozen xvla-aic-v4 + the agent's deterministic actor at its stored bound, port estimate
# on), exactly as eval/run_eval.sh runs them: RunResidualRL, ground truth on (logging only), 60 s, 6 cm/s, 0.4 rad/s,
# 30 N. Observer cameras: Ibraheem's scripts/observer_cameras.py + aic_smolvla.observer_recorder (static camera
# models, no collision geometry, so they don't affect the run). His repo is only read; outputs go to
#   $RUNS/videos/<label>/<policy>/  (episodes, observer frames, scoring.yaml, logs)
#   $RUNS/videos/<label>/mp4/<policy>_b<NN>.mp4   (one clip per board, video/make_clip.py)
# Single sim environment (AIC_ENV unset): the observer bridge doesn't join a parallel env's partition. Hold the GPU lock.
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
LABEL="${1:?label}"; POL="${2:?policy}"; AIC="$AIC_ROOT"
CONFIG="$(realpath "${3:-$AIC/data/configs/eval_s100_n12.yaml}")"
HERE="$(cd "$(dirname "$0")/.." && pwd)"; RUNS="${RUNS:-$RUNS_DIR}"
CLEAN="$DSRL/bin/aic-clean"; AGENTS="$AIC_DATA/dsrl_agents"; DET="$AIC_DATA/hf_models/aic-port-detector"
OUT="$RUNS/videos/$LABEL/$POL"; MEDIA="$RUNS/videos/$LABEL/mp4"; PY="$AIC/external/lerobot/.venv/bin/python"
NB=$(grep -cE '^  trial_[0-9]+:' "$CONFIG")
rm -rf "$OUT"; mkdir -p "$OUT/results" "$OUT/agent" "$MEDIA"; cp "$CONFIG" "$OUT/config.yaml"
unset AIC_ENV
export AIC_RECORD_DIR="$OUT/episodes" AIC_RESULTS_DIR="$OUT/results" AIC_SMOLVLA_LOG_DIR="$OUT/runs"
export AIC_SMOLVLA_MAX_LIN=0.06 AIC_SMOLVLA_MAX_ANG=0.4 AIC_SMOLVLA_MAX_DRIFT=0.4 AIC_SMOLVLA_MAX_FORCE=30 AIC_SMOLVLA_MAX_SECONDS=60
if [ -d "$AGENTS/$POL" ]; then
  CKPT=outputs/train/xvla-aic-v4; cp "$AGENTS/$POL/agent.pt" "$AGENTS/$POL/buffer.npz" "$OUT/agent/"
  SERVER_ARGS=(--rl-dir "$OUT/agent" --rl-mode noise --rl-noise-bound "$(cat "$AGENTS/$POL/bound")" --rl-port-detector "$DET")
  export AIC_RL_EVAL=1
else
  CKPT="outputs/train/$POL"; SERVER_ARGS=(--rl-dir "$OUT/agent"); export AIC_RL_ZERO_RESIDUAL=1
fi
python3 - "$OUT/manifest.json" <<PY
import json, subprocess, sys, time, hashlib
g = lambda d: subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump({"label": "$LABEL", "policy": "$POL", "checkpoint": "$CKPT", "server_args": "${SERVER_ARGS[*]}",
  "config": "$CONFIG", "config_sha256": hashlib.sha256(open("$CONFIG", "rb").read()).hexdigest(), "boards": $NB,
  "policy_noise_seed": "not set: a new run, not a replay of the eval episodes",
  "eee598_aic": g("$AIC"), "eee598_aic_dsrl": g("$HERE"), "started": time.strftime("%F %T")}, open(sys.argv[1], "w"), indent=1)
PY

if [ "$(docker inspect -f '{{.State.Running}}' aic_eval)" != "true" ]; then
  before=$(docker logs aic_eval 2>&1 | grep -c '^container_setup_done' || true); docker start aic_eval >/dev/null
  for _ in $(seq 300); do now=$(docker logs aic_eval 2>&1 | grep -c '^container_setup_done' || true)
    [ "$now" -gt "$before" ] && break; sleep 1; done
fi
pids=()
cleanup() {
  for p in "${pids[@]}"; do kill -INT -- "-$p" 2>/dev/null; done; sleep 5
  for p in "${pids[@]}"; do kill -9 -- "-$p" 2>/dev/null; done
}
trap cleanup EXIT
cd "$AIC"
setsid "$CLEAN" scripts/run_smolvla_server.sh "$CKPT" "${SERVER_ARGS[@]}" >"$OUT/server.log" 2>&1 & pids+=($!)
timeout 180 bash -c "until grep -q 'server ready' '$OUT/server.log'; do sleep 2; done" || { echo "server failed"; tail "$OUT/server.log"; exit 1; }
setsid "$CLEAN" scripts/run_policy.sh aic_smolvla.RunResidualRL >"$OUT/policy.log" 2>&1 & pids+=($!)
timeout 120 bash -c "until grep -q 'Using policy' '$OUT/policy.log'; do sleep 2; done" || echo "policy slow to start"
setsid "$CLEAN" scripts/run_sim.sh gazebo_gui:=false launch_rviz:=false ground_truth:=true \
  aic_engine_config_file:="$CONFIG" >"$OUT/sim.log" 2>&1 & pids+=($!)
sleep 15
setsid "$CLEAN" scripts/observer_cameras.py >"$OUT/observer_cameras.log" 2>&1 & pids+=($!)
(cd "$AIC/external/aic" && PYTHONPATH="$AIC/policy" exec setsid "$CLEAN" pixi run python -m aic_smolvla.observer_recorder \
  "$OUT/observer" overview side) >"$OUT/observer_recorder.log" 2>&1 & pids+=($!)
timeout "$(( NB * 150 + 300 ))" bash -c "until [ -f '$OUT/results/scoring.yaml' ]; do sleep 10; done"
status=$?
sleep 3
cleanup; trap - EXIT
docker stop -t 10 aic_eval >/dev/null 2>&1
rm -rf "$OUT"/results/bag_trial_*
echo "$POL: $(grep -E '^total' "$OUT/results/scoring.yaml" 2>/dev/null || echo "no score (exit $status)"), episodes $(ls -d "$OUT"/episodes/*/ 2>/dev/null | wc -l), observer frames $(find "$OUT/observer" -name '*.jpg' 2>/dev/null | wc -l)"
"$PY" "$HERE/video/make_clip.py" "$OUT" "$MEDIA"
exit $status
