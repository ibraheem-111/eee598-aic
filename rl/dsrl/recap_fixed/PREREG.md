# Pre-registration: Recap with fixed advantage labels

Written 2026-11-16 19:25 (lab PC), **before** the fixed-label or control model was trained or evaluated.
Baseline eval of xvla-aic-v4 / recap-v1 / recap-v2 was running at the time; the rule below doesn't depend on it.

## Question
Does tagging only correct-port insertions (and recommended-reward advantages) as "positive" in Recap's labels
make the fine-tuned X-VLA insert into the correct port more often, or end closer, than the same recipe with
Ibraheem's labels?

## Models (one training run each; no seed repeats: 0.9B model, ~1.5-2 h per run)
- **fixed**: `aic-recap-fixed` (aic-recap-v2's 585 demos + 360 rollouts, labels from `relabel_recap.py`),
  20k steps from xvla-aic-v4, Ibraheem's `train_xvla.sh` unchanged (the recap-v1 recipe).
- **control**: `aic-recap-v2` with its original labels, same recipe and steps. Only the labels differ.
- Reference: xvla-aic-v4, xvla-recap-v1, xvla-recap-v2 (Ibraheem's checkpoints).

## Eval
12 fixed boards (`make_trial_config.py --trials 12 --seed 100`, sha256 3c48355c...), 3 runs per board per
checkpoint (36 episodes), Ibraheem's limits (60 s, 6 cm/s, 0.4 rad/s, 30 N), zero residual, ground-truth TF for
logging only. Jobs that fail at startup (eval/check_job.py) are rerun and reported; no valid episode is dropped.

## Metrics (per checkpoint, n = 36 episodes over 12 boards)
1. Primary: **correct-port insertion rate** (insertion event matches target module/port).
2. Wrong-port insertion rate. 3. Mean official score (scoring.yaml). 4. Median final lateral offset
   (plug vs port, base x/y, last chunk) and axial offset. Partial-insertion and proximity terms reported separately.
CIs: 95% percentile bootstrap, resampling runs within board (stratified), 10,000 reps.

## Decision rule
- "Fixed labels help" only if fixed beats control on **correct-port rate by >= 3 episodes of 36 AND the
  board-stratified bootstrap CI of the difference excludes 0**. With ~0-2 insertions expected per 36 episodes this
  will very likely not be met; then the result is reported as "no detectable difference at n = 36".
- Secondary (reported, not a claim): wrong-port rate (expected lower for fixed), median lateral offset
  (difference with CI), mean score (difference with CI).
- Any outcome is reported, including fixed < control.
