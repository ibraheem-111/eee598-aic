#!/usr/bin/env bash
# Fixed-board insertion eval of X-VLA checkpoints, through eee598-aic's own rl_train.sh (unmodified) with
# AIC_RL_ZERO_RESIDUAL=1: the base policy alone, Ibraheem's eval limits (60 s, 6 cm/s, 0.4 rad/s, 30 N) and the
# privileged per-chunk logging (rl_steps.json) that reward_analysis/ reads.
#   eval/run_eval.sh <n_envs> <repeats> <config.yaml> <checkpoint_name>...
# Jobs = checkpoint x repeat (each job = all boards in the config), dealt round-robin to n parallel sim
# environments (AIC_ENV=i: own Zenoh port, ROS domain, Gazebo partition, server port; scripts/aic_env.sh).
# Outputs: $RUNS/<config>/<ckpt>_r<k>/ (episodes + manifest.json); round logs + scoring.yaml in
# $AIC_ROOT/outputs/rl/eval_<config>_<ckpt>_r<k>/. Valid finished jobs are skipped; invalid ones (eval/check_job.py)
# are moved to $RUNS/failed/ and rerun, up to 3 attempts.
# DSRL agents: a name with a folder $AGENTS/<name>/ (agent.pt, bound, optional buffer.npz) is run as the frozen
# xvla-aic-v4 plus that agent's deterministic actor (AIC_RL_EVAL=1: nothing trained or stored), RL_MODE=noise at
# the stored bound, camera port estimate on, through dsrl/rl_train_bound.sh (rl_train.sh + the bound flag).
# A folder with a file `mode` containing `residual` is a residual SAC agent instead (RL_MODE=residual, no bound,
# the server's default residual scale 0.02 m/s, as in Ibraheem's rl_train.sh).
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
N="${1:?n envs}"; REPS="${2:?repeats}"; CONFIG="$(realpath "${3:?config}")"; shift 3
AIC="${AIC:-$AIC_ROOT}"; RUNS="${RUNS:-$RUNS_DIR}"
CLEAN="$DSRL/bin/aic-clean"; HERE="$(cd "$(dirname "$0")" && pwd)"
AGENTS="${AGENTS:-$AIC_DATA/dsrl_agents}"; DET="${DET:-$AIC_DATA/hf_models/aic-port-detector}"
CNAME="$(basename "$CONFIG" .yaml)"; NB=$(grep -cE '^  trial_[0-9]+:' "$CONFIG")
jobs=(); for ck in "$@"; do for ((k = 0; k < REPS; k++)); do jobs+=("$ck:$k"); done; done
echo "$(date '+%F %T') ${#jobs[@]} jobs x $NB boards on $N envs: ${jobs[*]}"

# Start the container once and wait for distrobox's NVIDIA init (as rl_parallel.sh does); without it Gazebo
# CPU-renders at ~2% real time.
if [ "$(docker inspect -f '{{.State.Running}}' aic_eval)" != "true" ]; then
  before=$(docker logs aic_eval 2>&1 | grep -c '^container_setup_done' || true); docker start aic_eval >/dev/null
  for _ in $(seq 300); do now=$(docker logs aic_eval 2>&1 | grep -c '^container_setup_done' || true)
    [ "$now" -gt "$before" ] && break; sleep 1; done
fi
worker() {
  local i=$1 j ck k name rec
  for ((j = i; j < ${#jobs[@]}; j += N)); do
    ck="${jobs[j]%%:*}"; k="${jobs[j]##*:}"; name="eval_${CNAME}_${ck}_r$k"; rec="$RUNS/$CNAME/${ck}_r$k"
    mkdir -p "$rec"
    python3 - "$rec/manifest.json" <<PY
import json, subprocess, sys, time, hashlib
g = lambda d: subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump({"checkpoint": "$ck", "checkpoint_hf": "muhammad-ibraheem/$ck", "repeat": $k, "config": "$CONFIG",
  "config_sha256": hashlib.sha256(open("$CONFIG", "rb").read()).hexdigest(), "boards": $NB, "aic_env": $i,
  "board_seed": 100, "policy_noise_seed": "not set (X-VLA samples flow noise from torch's default RNG)",
  "zero_residual": $([ -d "$AGENTS/$ck" ] && echo False || echo True),
  "dsrl_agent": $([ -d "$AGENTS/$ck" ] && echo "{'dir': '$AGENTS/$ck', 'mode': '$(cat "$AGENTS/$ck/mode" 2>/dev/null || echo noise)', 'bound': $(cat "$AGENTS/$ck/bound" 2>/dev/null || echo 0), 'base': 'xvla-aic-v4', 'port_detector': '$DET'}" || echo None), "limits": {"max_lin": 0.06, "max_ang": 0.4, "max_drift": 0.4, "max_force": 30, "max_seconds": 60},
  "eee598_aic": g("$AIC"), "aic": g("$AIC/external/aic"), "lerobot": g("$AIC/external/lerobot"),
  "started": time.strftime("%F %T")}, open(sys.argv[1], "w"), indent=1)
PY
    rnd="$AIC/outputs/rl/$name/round_000_s100"
    if python3 "$HERE/check_job.py" "$rnd" "$rec" "$NB" >/dev/null 2>&1; then echo "$(date '+%F %T') env$i $name: already valid, skipped"; continue; fi
    for attempt in 1 2 3; do
      if [ -f "$rnd/scoring.yaml" ] && ! python3 "$HERE/check_job.py" "$rnd" "$rec" "$NB" >/dev/null; then
        # a failed attempt: keep it as evidence, then rerun from scratch
        f="$RUNS/failed/$CNAME/${ck}_r${k}_$(date +%H%M%S)"; mkdir -p "$f"
        mv "$AIC/outputs/rl/$name" "$f/rl_round"; find "$rec" -mindepth 1 -maxdepth 1 ! -name manifest.json -exec mv {} "$f/" \;
      fi
      if [ -d "$AGENTS/$ck" ]; then
        mkdir -p "$AIC/outputs/rl/$name/agent"; cp "$AGENTS/$ck/agent.pt" "$AIC/outputs/rl/$name/agent/"
        # The agent loader (policy/aic_smolvla/rl_agent.py) always reads buffer.npz. The published agents come without
        # their replay buffers; the deterministic eval (AIC_RL_EVAL=1) never samples it, so an empty one is enough.
        if [ -f "$AGENTS/$ck/buffer.npz" ]; then cp "$AGENTS/$ck/buffer.npz" "$AIC/outputs/rl/$name/agent/"
        else "$AIC/external/lerobot/.venv/bin/python" "$HERE/empty_buffer.py" "$AIC/outputs/rl/$name/agent"; fi
        mode="$(cat "$AGENTS/$ck/mode" 2>/dev/null || echo noise)"; bound=""
        [ "$mode" = noise ] && bound="$(cat "$AGENTS/$ck/bound")"
        ( cd "$AIC" && AIC_ENV=$i AIC_RL_EVAL=1 RL_MODE="$mode" RL_NOISE_BOUND="$bound" RL_PORT_DETECTOR="$DET" \
            RL_CONFIG="$CONFIG" AIC_RECORD_DIR="$rec" "$CLEAN" "$HERE/../dsrl/rl_train_bound.sh" "$name" outputs/train/xvla-aic-v4 1 "$NB" 100 ) \
          > "$rec/rl_train.log" 2>&1
      else
        ( cd "$AIC" && AIC_ENV=$i AIC_RL_ZERO_RESIDUAL=1 RL_CONFIG="$CONFIG" AIC_RECORD_DIR="$rec" \
            "$CLEAN" scripts/rl_train.sh "$name" "outputs/train/$ck" 1 "$NB" 100 ) > "$rec/rl_train.log" 2>&1
      fi
      v=$(python3 "$HERE/check_job.py" "$rnd" "$rec" "$NB"); ok=$?
      echo "$(date '+%F %T') env$i $name attempt $attempt: $v | $(grep -E '^total' "$rnd/scoring.yaml" 2>/dev/null)"
      [ $ok -eq 0 ] && break
    done
  done
}
for ((i = 0; i < N; i++)); do worker "$i" & sleep 60; done   # stagger (model loads, Gazebo launches); 30 s lost 2 of 3 first policy nodes
wait; echo "$(date '+%F %T') all jobs done"
