# Pre-registration: DSRL on X-VLA with noise bound ±5

Written 2026-11-17 (lab PC), **before** any ±5 episode was run.

## Question
The noise sweep (`noise_sweep/`, 2026-11-16) found that at the Nov 15 DSRL bound (±1.5 sd) the flow noise moves
X-VLA's executed 1 s chunk by ~2 mm laterally, against 2-4 cm lateral misses and 23 mm port spacing; at ±5 it is
~8-10 mm. Does DSRL with a ±5 bound improve on the base policy, where ±1.5 (Nov 15) did not?

## Runs (only the bound differs from Ibraheem's Nov 15 run)
- Base policy xvla-aic-v4 (frozen), `--rl-mode noise`, SAC actor chooses the 30x20 start noise, **bound ±5**,
  camera port estimate in the actor (`muhammad-ibraheem/aic-port-detector` + `cameras.json` rebuilt from static TF
  by `dsrl/make_cameras_json.py`; checked on 7 recorded episodes: lateral error < 1.3 mm, constant +45 / +16 mm in z
  = SFP / SC entrance depth, i.e. the detector's entrance keypoint vs the port frame).
- Ibraheem's reward unchanged (`RunResidualRL`: 100·Δd + 50 on insertion − force/safety penalties): one variable.
- Per seed 300 episodes = 15 rounds × 20 random boards, board seeds 30500-30514 (same boards for every seed).
- **3 seeds** (independent processes, AIC_ENV 0-2; the SAC agent does not set a torch seed, so seeds = independent
  runs with fresh agents). Fewer than the 5 the reporting standard asks for a figure: results are descriptive.
- Ibraheem's limits (60 s, 6 cm/s, 0.4 rad/s, 30 N). `dsrl/rl_train_bound.sh` = his rl_train.sh + the bound flag.

## Eval
Deterministic actor (AIC_RL_EVAL=1, nothing trained or stored) of each seed's final agent on the 12 fixed boards
(`eval_s100_n12.yaml`, seed 100) × 3 runs = 36 episodes per seed, same as every other checkpoint in
`results/eval_s100_table.md`. Reference evaluated the same way: Ibraheem's Nov 15 ±1.5 agent (HF
`aic-rl-agents/dsrl_xvla`). Base xvla-aic-v4 is already in the table (n = 36, mean score 26.9 [22.7, 30.6]).

## Metrics
1. Primary: mean official score per episode. 2. Correct-port / wrong-port insertion rate. 3. Median final lateral
offset. 4. Training curve: episode return per seed (rolling 20 episodes), and final distance.
CIs: 95% percentile bootstrap, runs resampled within board, 10,000 reps.

## Decision rule
"±5 helps" only if **all 3 seeds'** mean eval score exceeds base v4's (26.9) **and** the bootstrap CI of
(pooled ±5 − v4) mean score excludes 0. Otherwise: "no detectable improvement at ±5, 3 seeds". Report every seed
and every failed round; no seed is dropped or rerun except rounds that fail at startup (reported).
