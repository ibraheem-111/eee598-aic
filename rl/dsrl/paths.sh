# Shared locations for the scripts under rl/dsrl. Sourced by them; every value can be overridden from the environment.
#   AIC_ROOT  the eee598-aic checkout (two levels up from here): scripts/, policy/, external/, outputs/train/
#   AIC_DATA  downloaded data and local agents: hf_models/aic-port-detector, dsrl_agents/, rollouts/, hf/
#   RUNS_DIR  eval and video runs (per-episode recordings, scoring.yaml)
#   LOGS_DIR  run logs
#   GPU_LOCK  lock file for long GPU runs (flock "$GPU_LOCK" <cmd>). To share one GPU queue with the scripts in
#             scripts/, set it to the lock path they use.
DSRL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AIC_ROOT="${AIC_ROOT:-$(cd "$DSRL/../.." && pwd)}"
AIC_DATA="${AIC_DATA:-$AIC_ROOT/data}"
RUNS_DIR="${RUNS_DIR:-$AIC_ROOT/outputs/runs}"
LOGS_DIR="${LOGS_DIR:-$AIC_ROOT/logs}"
export GPU_LOCK="${GPU_LOCK:-/tmp/eee598_gpu.lock}"
mkdir -p "$LOGS_DIR"
