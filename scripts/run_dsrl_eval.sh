#!/usr/bin/env bash
# Seeded, paired evaluation of the DSRL / RL agents against the X-VLA base (rl/dsrl/README.md).
#
#   scripts/run_dsrl_eval.sh table
#       Recompute the 10 seeded comparisons from the committed per-episode CSVs
#       (rl/dsrl/reward_analysis/results/eval_s100*_episodes.csv) with rl/dsrl/dsrl/paired.py, without the simulator.
#       Writes outputs/dsrl_eval/table/ (one paired.py CSV per comparison + master_results.csv), prints the table and
#       checks it against the committed rl/dsrl/results/master_results.csv.
#
#   scripts/run_dsrl_eval.sh batch <batch_name> <n_envs> <agent> [<agent>...]
#       New evaluation batch in Gazebo: the base xvla-aic-v4 and every agent, each on the 12 held-out boards
#       (make_trial_config.py --trials 12 --seed 100, the boards of data/configs/eval_s100_n12.yaml) x 3 runs, all in
#       this batch, so the base is re-run next to the agents. Agents are folders in data/dsrl_agents/ (agent.pt,
#       bound), e.g. 3-6 seeds of one setting. Then the per-episode CSV, the paired comparison of the pooled agents
#       with this batch's base, and one row appended to rl/dsrl/results/master_results.csv.
#
# Statistic (rl/dsrl/dsrl/paired.py): mean official score per episode, agents minus base; 95% CI from a paired
# cluster bootstrap over the 12 boards (10,000 reps, percentile, rng seed 0); with >= 2 seeds also a two-way CI
# that resamples seeds as well. Needs the rl/dsrl venv: cd rl/dsrl && uv venv --python 3.12 && uv pip install -r requirements.txt
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/rl/dsrl/paths.sh"
PY="$DSRL/.venv/bin/python"
[ -x "$PY" ] || { echo "no $PY; set it up: cd rl/dsrl && uv venv --python 3.12 && uv pip install -r requirements.txt"; exit 1; }
R="$DSRL/reward_analysis/results"

# compare <name> <episodes csv> <out dir> <master csv> --base <ckpt>... --policy <ckpt>...
compare() {
  local name="$1" eps="$2" out="$3" master="$4"; shift 4
  local base=() policy=() side=""
  for x in "$@"; do case "$x" in --base) side=b ;; --policy) side=p ;; *) [ "$side" = b ] && base+=("$x") || policy+=("$x") ;; esac; done
  "$PY" "$DSRL/dsrl/paired.py" --out-dir "$out" --name "$name" --episodes "$eps" --base "${base[@]}" --policy "${policy[@]}" >/dev/null
  "$PY" "$DSRL/dsrl/master_row.py" --name "$name" --paired "$out/$name.csv" --episodes "$eps" \
    --base "${base[@]}" --policy "${policy[@]}" --append "$master" >/dev/null
}

case "${1:-}" in
table)
  OUT="$ROOT/outputs/dsrl_eval/table"; rm -rf "$OUT"; mkdir -p "$OUT"; M="$OUT/master_results.csv"
  S6=(dsrl-xvla-b1.5-s{0..5}); R6=(dsrl-xvla-b1.5-rec-s{0..5})
  compare dsrl_orig_reward_vs_base   "$R/eval_s100_n12_b15_episodes.csv"   "$OUT" "$M" --base xvla-aic-v4 --policy "${S6[@]}"
  compare dsrl_rec_reward_vs_base    "$R/eval_s100_n12_rec_episodes.csv"   "$OUT" "$M" --base xvla-aic-v4 --policy "${R6[@]}"
  compare reward_fix_rec_vs_orig     "$R/eval_s100_n12_rec_episodes.csv"   "$OUT" "$M" --base "${S6[@]}" --policy "${R6[@]}"
  compare dsrl_paper_entropy_vs_base "$R/eval_s100_n12_ent_episodes.csv"   "$OUT" "$M" --base xvla-aic-v4 --policy dsrl-xvla-b1.5-rec-ent-s{0..2}
  compare dsrl_b5_vs_base            "$R/eval_s100_episodes.csv"           "$OUT" "$M" --base xvla-aic-v4 --policy dsrl-xvla-b5-s{0..2}
  compare dsrl_nov15_first_vs_base   "$R/eval_s100_episodes.csv"           "$OUT" "$M" --base xvla-aic-v4 --policy dsrl-xvla-b1.5-nov15
  compare dsrl_nov15_rerun_vs_base   "$R/eval_s100_n12_b15_episodes.csv"   "$OUT" "$M" --base xvla-aic-v4 --policy dsrl-xvla-b1.5-nov15
  compare recap_v1_retrained_vs_base "$R/eval_s100_n12_repro_episodes.csv" "$OUT" "$M" --base xvla-aic-v4 --policy xvla-recap-v1-repro-s{1..3}-ckpt
  compare recap_v1_vs_base           "$R/eval_s100_n12_repro_episodes.csv" "$OUT" "$M" --base xvla-aic-v4 --policy xvla-recap-v1
  compare port_estimate_vs_base      "$R/eval_s100_n12_repro_episodes.csv" "$OUT" "$M" --base xvla-aic-v4 --policy xvla-port-v4
  "$PY" - "$M" <<'PY'
import sys
import pandas as pd
m = pd.read_csv(sys.argv[1])
for _, r in m.iterrows():
    two = "" if pd.isna(r.two_way_ci_low) else f"  two-way [{r.two_way_ci_low:.2f}, {r.two_way_ci_high:.2f}]"
    print(f"{r.comparison:28s} n={r.n_policy_episodes:3d}  {r.policy_mean:5.2f} vs {r.base_mean:5.2f}  "
          f"{r['diff']:+.2f} [{r.paired_ci_low:.2f}, {r.paired_ci_high:.2f}]{two}")
PY
  if [ -f "$DSRL/results/master_results.csv" ]; then
    if cmp -s "$M" "$DSRL/results/master_results.csv"; then echo "matches rl/dsrl/results/master_results.csv"
    else echo "DIFFERS from rl/dsrl/results/master_results.csv:"; diff "$DSRL/results/master_results.csv" "$M" || true; fi
  fi
  ;;
batch)
  NAME="${2:?batch name}"; NENV="${3:?n envs}"; shift 3; [ $# -ge 1 ] || { echo "give at least one agent"; exit 1; }
  CONF_DIR="$RUNS_DIR/configs"; mkdir -p "$CONF_DIR"; CONF="$CONF_DIR/eval_s100_n12_$NAME.yaml"
  "$AIC_ROOT/external/lerobot/.venv/bin/python" "$AIC_ROOT/scripts/make_trial_config.py" --trials 12 --seed 100 --out "$CONF" >/dev/null
  "$DSRL/eval/run_eval.sh" "$NENV" 3 "$CONF" xvla-aic-v4 "$@"
  ( cd "$DSRL" && "$PY" reward_analysis/eval_table.py --runs "$RUNS_DIR/eval_s100_n12_$NAME" )
  OUT="$ROOT/outputs/dsrl_eval/$NAME"; mkdir -p "$OUT"
  compare "${NAME}_vs_base" "$R/eval_s100_n12_${NAME}_episodes.csv" "$OUT" "$DSRL/results/master_results.csv" \
    --base xvla-aic-v4 --policy "$@"
  tail -n 1 "$DSRL/results/master_results.csv"
  ;;
*) sed -n 2,20p "$0"; exit 1 ;;
esac
