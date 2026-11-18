# Pre-registration: reproducing Ibraheem's results table (Recap v1 retrain + the two models not yet evaluated)

Written 2026-11-18 (lab PC), **before** any episode or training step of these runs. Runner: `pipeline/after_b15.sh`
(stage R), queued after the DSRL ±1.5 run.

## Question
Ibraheem's README (eee598-aic @ e83ad59) reports, on the 12 held-out boards (`eval_s100_n12.yaml`, board seed 100)
× 3 runs, deterministic, per-trial means (total / 36):

| Model | His total / 36 | Per trial | Ours so far (12 × 3, n = 36) |
|---|---|---|---|
| xvla-aic-v4 (base) | 1052 | 29.2 | 26.9 [22.7, 30.6] |
| xvla-recap-v1 (his best) | 1163 | 32.3 | 26.2 [23.6, 29.1] |
| xvla-recap-v2 | 949 | 26.4 | 28.6 [25.3, 32.1] |
| DSRL ±1.5 (Nov 15) | 1077 | 29.9 | 35.4 [31.7, 39.0] |
| residual SAC on X-VLA (Nov 12) | 1011 | 28.1 | not evaluated |
| xvla-port-v4 (port estimate in the state) | 896 | 24.9 | not evaluated |

(1) Does his best result, Recap v1 > v4, reproduce when the model is **retrained** from his dataset and recipe with
new seeds? (2) Where do the two models we haven't evaluated land on our protocol?

## Runs
**Recap v1 retrain, 3 seeds.** His recipe exactly (his `train_config.json` for xvla-recap-v1): dataset
`muhammad-ibraheem/aic-recap-v1` (585 demos + 100 rollouts, 685 episodes, 143,847 frames, his labels), X-VLA
fine-tuned 20,000 steps from xvla-aic-v4, batch 4, bf16, his `train_xvla.sh` copied to
`recap_repro/train_xvla_seed.sh` with one change: `--seed` = 1, 2, 3 (his run used lerobot's default, 1000).
Names `xvla-recap-v1-repro-s1..s3`. A training run that fails is reported, not retried.

**One eval batch** on `eval/eval_s100_n12_repro.yaml` (byte-identical copy of `eval_s100_n12.yaml`, sha256
3c48355c…; own folders), 3 parallel sims, 3 runs each, deterministic: `xvla-aic-v4` (base, first), `xvla-recap-v1`
(his checkpoint), the 3 retrained seeds, `residual-xvla-nov12` (his `aic-rl-agents/residual_xvla`, deterministic
actor on frozen v4, camera port estimate, residual scale 0.02 m/s as in his run), `xvla-port-v4` (his HF checkpoint;
its `aic_context.json` pointed at his local detector path, changed to our copy of the same HF detector).

## Decision rule (Recap v1 retrain)
CIs as in `dsrl/PREREG_b1.5.md` amendment 1 (`dsrl/paired.py`: cluster bootstrap over the 12 boards, paired,
10,000 reps, percentile 95%).
"The Recap v1 recipe improves on v4" only if the paired CI of (pooled 3 retrained seeds − this batch's v4) is
entirely above 0 **and** all 3 seeds' means exceed this batch's v4 mean. Paired CI entirely below 0: "the recipe is
worse than v4". Otherwise: "Recap v1's gain over v4 is not reproduced (no detectable difference, 3 seeds)".

## Reported, not part of a rule
- His recap-v1 checkpoint vs this batch's v4 (paired); the retrained seeds vs his checkpoint (paired).
- Residual SAC and xvla-port-v4 vs this batch's v4 (paired), with his reported per-trial number beside ours.
- Unpaired and two-way CIs; correct-/wrong-port insertions; median lateral offset.
- Test-retest: v4 and recap-v1 are now measured in two (v4: three) separate batches on identical boards; report each
  batch's mean and the spread, as the size of batch-to-batch variation on this protocol.
Every seed and every failed job is reported; nothing is dropped or rerun except as `eval/run_eval.sh` already does
for jobs whose policy node failed at startup (invalid job, up to 3 attempts, logged).
