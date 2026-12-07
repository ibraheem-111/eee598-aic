# Pre-registration: DSRL ±1.5 with the recommended reward, 6 seeds

Written 2026-11-18 (lab PC), **before** any episode of this run and before any eval of the ±1.5 his-reward seeds.
Runner: `dsrl/run_rec.sh` (stage D of `pipeline/after_b15.sh`).

## Question
Does training DSRL with the recommended reward (`reward_analysis/REPORT.md` §4) instead of Ibraheem's reward give a
better policy, everything else equal? The current reward pays +50 for a wrong-port insertion and ~0.44 per cm of
lateral correction near the port; the recommended one is the scorer's own Tier 3 as a potential (+75 correct port,
−12 wrong port), plus lateral-alignment and far-progress potentials (Spearman 0.86 with the official score on 216 eval
episodes, vs 0.35).

## Runs
Identical to `dsrl/PREREG_b1.5.md` (bound ±1.5, frozen xvla-aic-v4, `--rl-mode noise`, camera port estimate in the
actor, his limits, 6 seeds × 300 episodes = 15 rounds × 20 boards, board seeds 30500-30514, two batches of 3 sims)
**except the reward**: policy node `aic_dsrl.RunRecReward` (`dsrl/policy/aic_dsrl/RunRecReward.py`, a subclass of his
RunResidualRL; his repo untouched):

    r = ΔΦ_tier3 + ΔΦ_align + ΔΦ_far − 12 once cumulative time over 20 N exceeds 1 s
        + at the last chunk, if Φ_tier3 > 0: duration (0-12) + efficiency (0-6)

Not included online: the jerk bonus (0-6) and the off-limit contact term (−24). No safety-stop penalty. Checked
before the run: on the 360 recorded eval episodes this composition equals the offline recommended return minus the
jerk bonus to 1e-14 (`dsrl/check_rec_reward.py`). A 2-board smoke test (board seed 30599) must finish both episodes
with the new reward, or the run doesn't start. Names `dsrl_b1.5_rec_s0..s5`, agents `dsrl-xvla-b1.5-rec-s0..s5`.

## Eval
One batch on `eval/eval_s100_n12_rec.yaml` (byte-identical copy of `eval_s100_n12.yaml`, sha256 3c48355c…), 3 runs
each, deterministic actor (the eval node is his RunResidualRL; with nothing trained the reward only gets logged):
`xvla-aic-v4` first, the 6 rec seeds, then the 6 his-reward ±1.5 seeds (`dsrl/PREREG_b1.5.md`) re-run in this batch.

## Decision rule
CIs: `dsrl/paired.py`, cluster bootstrap over the 12 boards, paired, 10,000 reps, percentile 95%.
**Primary (reward vs reward):** "the recommended reward improves DSRL ±1.5" only if the paired CI of (pooled 6 rec
seeds − pooled 6 his-reward seeds, both from this batch) is entirely above 0 **and** at least 5 of the 6 rec seeds'
means exceed the pooled his-reward mean. Paired CI entirely below 0: "the recommended reward is worse".
Otherwise: "no detectable difference between the rewards, 6 seeds each".
**Secondary (vs base):** the `PREREG_b1.5.md` amendment-1 rule applied to the rec seeds vs this batch's v4.

## Reported, not part of a rule
Two-way CI (boards × seeds on both sides) and unpaired CI; correct-/wrong-port insertions; median lateral and axial
offset; training curves (rolling 20 episodes, mean ± 1 sample SD over seeds) of the **official score per training
episode** (from each round's scoring.yaml, comparable across the two rewards; the returns are not) and of the final
plug-port distance; the his-reward seeds' means in this batch vs their own batch (test-retest).
Every seed and every failed round is reported; no seed is dropped or rerun.
