#!/usr/bin/env bash
# DSRL on X-VLA at noise bound ±BOUND (dsrl/PREREG.md): SEEDS independent training runs in parallel sim environments
# (one per AIC_ENV), each ROUNDS x TRIALS random boards from SEED0, then the deterministic eval of every seed's
# final agent (and the Nov 15 ±1.5 agent) on the 12 fixed boards x 3 via eval/run_eval.sh.
#   setsid nohup sg docker -c "flock $GPU_LOCK dsrl/run_dsrl.sh" > logs/dsrl_b5.log 2>&1 &
# Training resumes: rl_train.sh skips rounds with a scoring.yaml and the agent is saved after every episode, so
# a seed whose round fails (timeout) is restarted, up to 3 attempts; every restart is logged.
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/paths.sh"   # AIC_ROOT, AIC_DATA, RUNS_DIR, LOGS_DIR, DSRL
HERE="$(cd "$(dirname "$0")/.." && pwd)"; LOGS="$LOGS_DIR"
AIC="$AIC_ROOT"; CLEAN="$DSRL/bin/aic-clean"; DET="$AIC_DATA/hf_models/aic-port-detector"
# IDX0: first seed index (a second batch of seeds reuses AIC_ENV 0..SEEDS-1); NO_EVAL=1: train only;
# EVAL_REF=0: leave the Nov 15 agent out of the eval (already evaluated).
# SAC_FIX=paper: the DSRL paper's entropy setting (dsrl/sac_fix/); run tag gets _ent, agents -ent.
# SKIP_TRAIN=1: eval only.
# REWARD=rec: the recommended reward (policy node aic_dsrl.RunRecReward, dsrl/PREREG_rec.md); run tag dsrl_b<B>_rec,
# agents dsrl-xvla-b<B>-rec-s<i>. Default: his reward, unchanged.
# Eval plan: dsrl/eval_plan_<TAG>.sh, if present, may set EVAL_CONFIG (default eval_s100_n12.yaml) and
# EVAL_FIRST / EVAL_LAST (policies evaluated in the same batch, before / after the seeds).
IDX0="${IDX0:-0}"; NO_EVAL="${NO_EVAL:-0}"; EVAL_REF="${EVAL_REF:-1}"
BOUND="${BOUND:-5}"; SEEDS="${SEEDS:-3}"; ROUNDS="${ROUNDS:-15}"; TRIALS="${TRIALS:-20}"; SEED0="${SEED0:-30500}"
CKPT="outputs/train/xvla-aic-v4"; TAG="dsrl_b${BOUND}"; AG="dsrl-xvla-b${BOUND}"; POLICY="aic_smolvla.RunResidualRL"
RDESC="RunResidualRL unchanged (100*delta d + 50 insertion - force/safety penalties)"
if [ "${REWARD:-his}" = rec ]; then TAG="${TAG}_rec"; AG="${AG}-rec"; POLICY="aic_dsrl.RunRecReward"
  RDESC="recommended (dsrl/policy/aic_dsrl/RunRecReward.py: scorer Tier 3 potential + align + far shaping, force time, Tier 2 terminal)"; fi
SACDESC="his ResidualSAC unchanged (target entropy -act_dim, entropy term in the critic target)"
if [ "${SAC_FIX:-none}" = paper ]; then TAG="${TAG}_ent"; AG="${AG}-ent"
  export AIC_SAC_FIX=paper PYTHONPATH="$HERE/dsrl/sac_fix${PYTHONPATH:+:$PYTHONPATH}"
  SACDESC="DSRL paper setting via dsrl/sac_fix/sitecustomize.py: target entropy -act_dim/2, no entropy term in the critic target"; fi
EVAL_CONFIG="$AIC/data/configs/eval_s100_n12.yaml"; EVAL_FIRST=""; EVAL_LAST=""
[ -f "$HERE/dsrl/eval_plan_${TAG}.sh" ] && . "$HERE/dsrl/eval_plan_${TAG}.sh"
say() { echo "$(date '+%F %T') $*"; }

if [ "$(docker inspect -f '{{.State.Running}}' aic_eval)" != "true" ]; then
  before=$(docker logs aic_eval 2>&1 | grep -c '^container_setup_done' || true); docker start aic_eval >/dev/null
  for _ in $(seq 300); do now=$(docker logs aic_eval 2>&1 | grep -c '^container_setup_done' || true)
    [ "$now" -gt "$before" ] && break; sleep 1; done
fi

seed_run() {  # <i>: one independent training run in AIC_ENV=i, seed index IDX0+i
  local i=$1 name="${TAG}_s$((IDX0 + $1))" st
  mkdir -p "$AIC/outputs/rl/$name"
  python3 - "$AIC/outputs/rl/$name/manifest.json" <<PY
import json, subprocess, sys, time
g = lambda d: subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump({"run": "$name", "seed_index": $((IDX0 + i)), "aic_env": $i, "base_checkpoint": "xvla-aic-v4 (frozen)",
  "rl_mode": "noise (DSRL)", "noise_bound_sd": $BOUND, "port_detector": "$DET", "rounds": $ROUNDS, "trials_per_round": $TRIALS,
  "board_seeds": [$SEED0, $SEED0 + $ROUNDS - 1], "torch_seed": "not set (agent unseeded; seeds = independent processes)",
  "reward": "$RDESC", "policy_node": "$POLICY", "sac": "$SACDESC",
  "limits": {"max_lin": 0.06, "max_ang": 0.4, "max_drift": 0.4, "max_force": 30, "max_seconds": 60},
  "script": "dsrl/rl_train_bound.sh", "eee598_aic": g("$AIC"), "eee598_aic_dsrl": g("$HERE"), "started": time.strftime("%F %T")},
  open(sys.argv[1], "w"), indent=1)
PY
  for attempt in 1 2 3; do
    ( cd "$AIC" && AIC_ENV=$i RL_MODE=noise RL_NOISE_BOUND="$BOUND" RL_PORT_DETECTOR="$DET" RL_POLICY="$POLICY" \
        "$CLEAN" "$HERE/dsrl/rl_train_bound.sh" "$name" "$CKPT" "$ROUNDS" "$TRIALS" "$SEED0" ) >> "$LOGS/${name}.log" 2>&1
    st=$?
    say "$name attempt $attempt exit $st, episodes $(wc -l < "$AIC/outputs/rl/$name/agent/episodes.jsonl" 2>/dev/null || echo 0)"
    [ $st -eq 0 ] && break
  done
  "$AIC/scripts/aic_env_stop.sh" "$i" >/dev/null 2>&1
  return $st
}

say "train: $SEEDS seeds (from index $IDX0) x $ROUNDS rounds x $TRIALS boards, bound ±$BOUND, boards from seed $SEED0"
pids=()
if [ "${SKIP_TRAIN:-0}" = 1 ]; then say "SKIP_TRAIN=1: no training, eval of the existing agents only"
else
  for ((i = 0; i < SEEDS; i++)); do seed_run "$i" & pids+=($!); sleep 60; done
  for p in "${pids[@]}"; do wait "$p"; done
fi

agents=()
[ "$NO_EVAL" = 1 ] && { say "dsrl done (train only)"; exit 0; }
for ((i = IDX0; i < IDX0 + SEEDS; i++)); do
  src="$AIC/outputs/rl/${TAG}_s$i/agent"; dst="$AIC_DATA/dsrl_agents/${AG}-s$i"
  if [ -f "$src/agent.pt" ]; then
    mkdir -p "$dst"; cp "$src/agent.pt" "$src/buffer.npz" "$dst/"; echo "$BOUND" > "$dst/bound"; agents+=("${AG}-s$i")
  else say "seed $i has no agent, not evaluated"; fi
done
[ "$EVAL_REF" = 1 ] && agents+=(dsrl-xvla-b1.5-nov15)
agents=($EVAL_FIRST "${agents[@]}" $EVAL_LAST)
say "eval on $(basename "$EVAL_CONFIG") (sha256 $(sha256sum "$EVAL_CONFIG" | cut -c1-16)): ${agents[*]}"
"$HERE/eval/run_eval.sh" 3 3 "$EVAL_CONFIG" "${agents[@]}" > "$LOGS/eval_s100_${TAG}.log" 2>&1
grep -E "attempt|skipped" "$LOGS/eval_s100_${TAG}.log"
say "dsrl done"
