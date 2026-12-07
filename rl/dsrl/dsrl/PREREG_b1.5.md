# Pre-registration: DSRL on X-VLA at noise bound ±1.5, 6 seeds

Written 2026-11-18 (lab PC), **before** any episode of this run.

## Question
On our fixed eval (12 boards × 3 runs, deterministic actor) Ibraheem's Nov 15 DSRL ±1.5 agent scored 35.4
[31.7, 39.0] vs 26.9 [22.7, 30.6] for its frozen base xvla-aic-v4: +8.5 [3.2, 14.0] (`dsrl/verdict.py`). That was one
agent and not pre-registered. In a separate single video run of the same 12 boards it scored lower than v4
(305 vs 393 total). Does DSRL at ±1.5 reliably improve on v4 when the training is repeated with new seeds?

## Runs (a replication of the Nov 15 run; only the seeds and the training boards differ)
- Same as the ±5 run (`dsrl/PREREG.md`) except the bound: frozen xvla-aic-v4, `--rl-mode noise`, SAC actor chooses
  the 30×20 start noise, **bound ±1.5** (the Nov 15 value and the server default), camera port estimate in the actor
  (same detector + `cameras.json`), Ibraheem's reward unchanged, his limits (60 s, 6 cm/s, 0.4 rad/s, 30 N).
- Per seed 300 episodes = 15 rounds × 20 random boards, board seeds 30500-30514: the same training boards as the ±5
  seeds (the Nov 15 run used 500-514).
- **6 seeds** `dsrl_b1.5_s0`..`s5` (independent processes with fresh agents; the agent sets no torch seed), in two
  batches of 3 parallel sim environments (AIC_ENV 0-2): s0-s2, then s3-s5.
- Rounds that fail at startup are handled as in the ±5 run: logged and reported, not rerun (the round loop treats a
  round with a scoring.yaml as done). A seed whose training process fails is restarted (up to 3 attempts, logged).

## Eval
Each seed's final agent, deterministic (AIC_RL_EVAL=1), on `eval_s100_n12.yaml` × 3 runs = 36 episodes per seed,
216 pooled, exactly as every other row of `results/eval_s100_table.md`. v4 and the Nov 15 agent are not re-run
(already n = 36 each in the table).

## Metrics
1. Primary: mean official score per episode. 2. Correct-port / wrong-port insertions. 3. Median final lateral and
axial offset; score by tier. 4. Training curves (rolling 20 episodes, mean ± 1 sample SD over seeds, common budget).
CIs: 95% percentile bootstrap, runs resampled within board for each seed independently, 10,000 reps.

## Decision rule
"DSRL ±1.5 improves on v4" only if the bootstrap CI of (pooled 6 seeds − v4) mean score excludes 0 on the positive
side **and** at least 5 of the 6 seeds' mean scores exceed v4's 26.9. If the CI excludes 0 on the negative side:
"DSRL ±1.5 is worse than v4". Otherwise: "no detectable improvement at ±1.5, 6 seeds".
Also reported, not part of the rule: where the Nov 15 agent's 35.4 falls among the 6 seeds; pooled ±1.5 − pooled ±5.
Every seed and every failed round is reported; no seed is dropped or rerun.

## Amendment 1 — 2026-11-18, during training batch 1, before any ±1.5 eval episode
Requested by Chinmay before the result. Written while seeds s0-s2 train; no eval of any ±1.5 seed has run, and the
training returns of this run have not been looked at (only the server's start line, to check the bound).

**Baseline in the same batch.** The eval batch now runs, in one queue on the same 3 sim envs, 3 runs each of:
`xvla-aic-v4` (base, first), the 6 seeds, and the Nov 15 agent (last), on `eval/eval_s100_n12_b15.yaml` — a
byte-identical copy of `eval_s100_n12.yaml` (sha256 3c48355c…), renamed only so these runs get their own folders and
results (`runs/eval_s100_n12_b15/`, `results/eval_s100_n12_b15_*`). Same 12 boards, board seed 100. The comparison
uses **this batch's base runs**, not the old 26.9. (`dsrl/eval_plan_dsrl_b1.5.sh`, read by `dsrl/run_dsrl.sh`.)

**CI paired by board** (`dsrl/paired.py`): cluster bootstrap over the 12 boards, each resampled board contributing
(policy mean − base mean) on that board, 10,000 reps, percentile 95%.

**Decision rule (replaces the one above).** "DSRL ±1.5 improves on v4" only if the **paired** CI of
(pooled 6 seeds − this batch's base) excludes 0 on the positive side **and** at least 5 of the 6 seeds' means exceed
this batch's base mean. Paired CI entirely below 0: "DSRL ±1.5 is worse than v4". Otherwise "no detectable
improvement at ±1.5, 6 seeds".

**Also reported, not part of the rule:** the unpaired CI (runs within board, the earlier method) and the
two-way CI (boards × seeds resampled); the same comparisons against the old base (26.9, n = 36); the Nov 15 agent's
re-run vs this batch's base (paired); leave-one-board-out range of the pooled difference.

**Nov 15 vs v4 redone paired, on the existing runs (before this batch):** +8.5, paired CI [1.6, 17.7] (unpaired
[3.2, 13.9]); Nov 15 ahead on 8 of 12 boards; leave-one-board-out +4.8 to +9.6 — without board 6 (one of its 2
correct insertions; the other is board 8) it is +4.8. `results/dsrl_nov15_vs_v4_paired.csv`.
