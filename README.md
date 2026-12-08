> This branch holds my DSRL repo with its history (a copy of my private repository `Chinmay-Prashanth/eee598-aic-dsrl`,
> with private material removed). The integrated version, wired to this repo's checkpoints, data and Gazebo scorer and with one
> entry point (`scripts/run_dsrl_eval.sh`), is in [`rl/dsrl/`](https://github.com/ibraheem-111/eee598-aic/tree/main/rl/dsrl)
> on `main`; use that one to run things.

# Chinmay's contribution: DSRL runs, reward audit and seeded evaluation

**Links**
- Integrated version on `main`: [`rl/dsrl/`](https://github.com/ibraheem-111/eee598-aic/tree/main/rl/dsrl), merged in [PR #2](https://github.com/ibraheem-111/eee598-aic/pull/2)
- This branch: [`dsrl-standalone`](https://github.com/ibraheem-111/eee598-aic/tree/dsrl-standalone)
- Integration branch: [`integrate-dsrl`](https://github.com/ibraheem-111/eee598-aic/tree/integrate-dsrl)
- Trained agents (18, weights only): [`chin1707/eee598-dsrl-agents`](https://huggingface.co/chin1707/eee598-dsrl-agents) on Hugging Face

My part of the EEE 598 project (Chinmay Prashanth): testing RL on top of the X-VLA base policy, finding and fixing a
reward bug, and the seeded, paired evaluation used for the final comparisons. It builds on Ibraheem's pipeline in
[`ibraheem-111/eee598-aic`](https://github.com/ibraheem-111/eee598-aic): the X-VLA checkpoints, the policy server and its DSRL noise mode (`--rl-mode noise`), the SAC agent
(`policy/aic_smolvla/rl_agent.py`), the RL training loop (`scripts/rl_train.sh`), RECAP, and the first DSRL agent
(Nov 15). What is here:

1. **DSRL runs with independent seeds.** A SAC actor picks the 30 × 20 start noise w ∈ [−b, b]^600 that X-VLA's
   flow-matching head turns into a 1 s action chunk (one RL step = one chunk; X-VLA's weights don't change).
   Settings: bound ±1.5 and ±5, the original and the recommended reward, and the DSRL paper's entropy setting.
2. **Reward audit and fix.** The RL reward used for DSRL and RECAP, checked term by term against the official
   scorer. It paid the same +50 for an insertion into any port, where the scorer gives +75 for the target port and
   −12 for a wrong one. The recommended reward mirrors the scorer's terms (`dsrl/policy/aic_dsrl/RunRecReward.py`).
3. **Seeded, paired evaluation.** The base is re-run in every evaluation batch on the same 12 held-out boards × 3
   runs; methods are pooled over independent training seeds and compared with a bootstrap over boards.
4. **RECAP checks.** RECAP round 1 retrained with 3 seeds, and RECAP relabelled with the recommended reward.
5. **Diagnostics.** How far X-VLA's output moves with its input noise, where failed episodes end, and why the SAC
   learner diverges.

It doesn't change Ibraheem's code: `dsrl/rl_train_bound.sh` is a copy of his `scripts/rl_train.sh` with one extra flag
(the noise bound), and `RunRecReward.py` subclasses his `policy/aic_smolvla/RunResidualRL.py` to swap in the
recommended reward.

## Layout

```
dsrl/              DSRL runs (run_dsrl.sh, run_rec.sh, run_ent.sh), pre-registrations (PREREG*.md),
                   paired.py (paired bootstrap), sac_health.py, ablation/ (CPU SAC ablation),
                   policy/aic_dsrl/RunRecReward.py (policy node with the recommended reward)
reward_analysis/   reward_features.py (scorer mirror per chunk), REPORT.md, eval_table.py, summary_methods.py,
                   e3_offsets.py, results/ (per-episode CSVs, tables, figures)
eval/              run_eval.sh (fixed-board eval in Gazebo), the 12-board config, check_job.py
recap_fixed/       RECAP relabelled with the recommended reward
recap_repro/       RECAP round 1 retrained with 3 seeds
noise_sweep/       how far X-VLA's chunk moves across noise samples (no simulator)
video/             evaluation videos and clips
docs/              SETUP_LINUX.md, SETUP_WSL.md
```

## Setup

The scripts on this branch expect Ibraheem's repo next to this one, at `~/eee598-aic`, and downloaded data in
`~/aic_data` (`docs/SETUP_LINUX.md`). Analysis only: `uv venv --python 3.12 && uv pip install -r requirements.txt`.

The 18 DSRL agents trained here are in [`chin1707/eee598-dsrl-agents`](https://huggingface.co/chin1707/eee598-dsrl-agents)
(`agent.pt` and `bound`; the replay buffers, needed only for the SAC health check, are not published). The Nov 15
agent is Ibraheem's, in `muhammad-ibraheem/aic-rl-agents` (`dsrl_xvla/`).

## Evaluation protocol

- **Boards:** the 12 held-out boards of `eval/eval_s100_n12_*.yaml` (`make_trial_config.py --trials 12 --seed 100`),
  3 runs each: n = 36 episodes per checkpoint, 36 × seeds per pooled method. DSRL actors run deterministically.
- **Same-batch base:** the simulator isn't bit-reproducible, so the base is re-run in every batch, and each method is
  compared with the base of its own batch.
- **Statistic** (`dsrl/paired.py`): mean official score per episode, method minus base. 95% CI from a paired cluster
  bootstrap over the 12 boards (10,000 reps, percentile, rng seed 0). With ≥ 2 seeds also a two-way CI that resamples
  seeds as well; it is reported but not part of the decision rule.
- **Decision rule** (pre-registered): "improves" needs the paired CI entirely above 0 and every seed above the base;
  "worse" needs the CI entirely below 0; anything else is no detectable difference.

## Results

Score numbers are recomputed with `dsrl/paired.py` from the per-episode CSVs in `reward_analysis/results/`
(in the integrated version: `scripts/run_dsrl_eval.sh table`). Difference = method − base, mean official
score per episode (max 100), 2 decimals; paired 95% CI = bootstrap over the 12 boards; two-way CI = boards and seeds
resampled (only with ≥ 2 seeds). Correct / wrong = the method's correct-port and wrong-port insertions.
The written reports round these to 1 decimal.

| Comparison | Batch | n | Method | Base | Difference [paired 95% CI] | Two-way CI | Correct / wrong |
|---|---|---:|---:|---:|---|---|---|
| DSRL ±1.5, original reward, 6 seeds | b15 | 216 | 22.82 | 29.41 | −6.60 [−12.54, −0.58] | [−13.83, 0.19] | 0 / 6 |
| DSRL ±1.5, recommended reward, 6 seeds | rec | 216 | 28.67 | 30.88 | −2.21 [−6.21, 1.62] | [−6.93, 2.92] | 8 / 1 |
| Reward fix, DSRL vs DSRL (not vs the base): recommended − original reward, 6 + 6 seeds | rec | 216 | 28.67 | 23.13 | +5.54 [1.61, 9.88] | [−0.05, 12.28] | 8 / 1 |
| DSRL ±1.5, recommended reward, DSRL paper's entropy setting, 3 seeds | ent | 108 | 27.41 | 29.54 | −2.13 [−7.88, 4.36] | [−9.50, 7.61] | 4 / 3 |
| DSRL ±5, original reward, 3 seeds | eval_s100 | 108 | 12.83 | 26.86 | −14.03 [−19.58, −8.83] | [−21.18, −6.74] | 0 / 0 |
| Nov 15 DSRL agent (Ibraheem's), first eval | eval_s100 | 36 | 35.39 | 26.86 | +8.53 [1.58, 17.69] | – | 2 / 1 |
| Nov 15 DSRL agent, re-run | b15 | 36 | 31.32 | 29.41 | +1.91 [−4.25, 8.04] | – | 0 / 0 |
| RECAP round 1 retrained, 3 seeds | repro | 108 | 28.29 | 29.94 | −1.65 [−5.56, 2.18] | [−6.18, 2.62] | 0 / 2 |
| RECAP round 1 (Ibraheem's checkpoint) | repro | 36 | 30.93 | 29.94 | +1.00 [−6.33, 8.39] | – | 1 / 1 |
| X-VLA + port estimate (Ibraheem's checkpoint) | repro | 36 | 31.77 | 29.94 | +1.83 [−3.30, 6.64] | – | 1 / 0 |

What the table says, under the pre-registered rule:

- **No pre-registered comparison against the base has a CI above zero; two are below zero** (original reward,
  −6.60 [−12.54, −0.58]; ±5, −14.03 [−19.58, −8.83]). The Nov 15 agent's first evaluation was +8.53 [1.58, 17.69]
  (not pre-registered); a same-batch re-run gave +1.91 [−4.25, 8.04].
- **The reward fix compares DSRL with DSRL, not with the base, and it is not seed-robust.** With boards resampled,
  DSRL with the recommended reward is ahead of DSRL with the original reward, +5.54 [1.61, 9.88], and all 6 recommended-reward seeds are above the original-reward mean. With seeds resampled
  as well, the interval is [−0.05, 12.28] and includes zero. Against the base, the recommended reward shows no
  detectable difference (−2.21 [−6.21, 1.62]). Correct-port insertions are rare everywhere: recommended
  reward 8 correct and 1 wrong in 216 episodes, original reward 0 and 6 in 216, paper entropy setting 4 and 3 in 108,
  the base 3 correct in 144 (the 4 batches on the 12 boards). With counts this small, success rates aren't compared.
- **A single run isn't enough.** The Nov 15 agent's first evaluation did not hold up when re-run next to the base
  (first point). The base itself scored 26.86 to 30.88 per episode over the
  5 batches in which it was re-run (eval_s100, b15, rec, repro, ent; 36-episode totals 967.0 to 1111.7), and 29.41 to
  30.88 over the 4 batches on the 12 boards (b15, rec, repro, ent). This is why every comparison uses the base of
  its own batch.

The single-run scores in Ibraheem's README (722 … 1229 over 36 trials) were reported without per-episode data,
so they can't be recomputed here.

**Where the base misses** (`reward_analysis/e3_offsets.py`, final plug position from the scorer's TF; medians with a
within-board bootstrap of episodes, 10,000 reps, not `paired.py`): over the 141 base episodes without a correct-port
insertion (4 batches on the 12 boards), the plug ends a median **44.0 mm [41.0, 48.4]** to the side of the target
port; over all 144 base episodes, 43.8 mm [40.4, 47.7]. Its height is within a few millimetres of the port's entrance
(median −2.2 mm), so the misses are sideways, not short. Neighbouring SFP ports are 23.2 mm apart.

**Why DSRL has little room** (`noise_sweep/`, no simulator, 200 demo frames × 32 noise samples, 1 s of each chunk):
at ±1.5 the chunk's lateral endpoint moves a median 2.2 mm across noise samples for the base (2.3 mm for RECAP
round 1); at ±5, 7.7 mm (9.8 mm). That is small against a 44 mm miss, and the ±5 agents were worse than the base.

**The SAC learner diverged in every run** (`dsrl/sac_health.py` → `reward_analysis/results/sac_health.csv`): the 15
agents with the original entropy setting end with entropy temperature α = 34–249 and mean critic values of
1.7·10⁶–1.6·10⁷; the 3 with the DSRL paper's entropy setting end with α = 2.4–14.4 and 0.8·10⁶–3.7·10⁶, against a
per-step reward of 0.11–0.61. Logged episode returns under the original reward (20-episode rolling mean,
`reward_analysis/results/dsrl_b*_curves.csv`) range from −2.64 to 25.67 for the ±1.5 runs and −4.08 to 22.27 for
the ±5 runs. A CPU ablation on a stand-in (the same SAC code and 600-dim action, a fixed linear
decoder in place of X-VLA; 7 variants × 10 seeds, `dsrl/ablation/`) diverged in every run, so none of the tested
changes removes it. These runs therefore test the learner as configured, not DSRL as a method.

**Reward audit** (`reward_analysis/REPORT.md`): in the 380 logged RECAP rollouts there are 15 insertions, 10 of
them into the wrong port, and the original reward paid all 15 the same +50. On 216 evaluation episodes (the base and
five RECAP checkpoints in the first batch, 36 each), the episode return's Spearman correlation with the official
score is 0.35 for the original reward and 0.86 for the recommended one.

## Pre-registrations

Each comparison's rule was written down before its first episode: `dsrl/PREREG.md` (±5), `dsrl/PREREG_b1.5.md`
(±1.5, original reward, with amendment 1: same-batch base and the paired CI), `dsrl/PREREG_rec.md` (recommended
reward), `recap_fixed/PREREG.md` (RECAP relabelled), `recap_repro/PREREG.md` (RECAP retrained), `dsrl/PREREG_ent.md` (the DSRL paper's
entropy setting) and `dsrl/ablation/PREREG.md` (the SAC ablation). The last two were written on 2026-11-21 in a
project log and copied from it word for word on 2026-12-07.

## The reward fix

| | Correct port | Wrong port | Progress | Force |
|---|---|---|---|---|
| Official scorer (Tier 3 / Tier 2) | +75 | −12 | 0–25 proximity, 38–50 partial insertion | −12 over 20 N for > 1 s |
| Original RL reward | +50 | **+50** | 100 · Δd (1 per cm) | −0.5 per chunk over 20 N |
| Recommended reward | the scorer's Tier 3 as a potential | −12 | Φ_align + Φ_far shaping | the scorer's −12 |

Details and checks in `reward_analysis/REPORT.md`.
