# EEE 598 · RL for AIC cable insertion (reward + DSRL)

Chinmay Prashanth's part of the EEE 598 team project: making RL work on top of the team's X-VLA policy for the
Intrinsic AI for Industry Challenge cable-insertion task. The simulator, VLA training and RL training code are in
[`ibraheem-111/eee598-aic`](https://github.com/ibraheem-111/eee598-aic); DSRL for π₀ is in
[`Chinmay-Prashanth/dsrl_pi0`](https://github.com/Chinmay-Prashanth/dsrl_pi0).

| | |
|---|---|
| [`docs/STATUS.md`](docs/STATUS.md) | where things stand and what's next |
| [`reward_analysis/REPORT.md`](reward_analysis/REPORT.md) | the official scorer's terms, how well the current RL reward matches them, the recommended reward |
| [`docs/SETUP_LINUX.md`](docs/SETUP_LINUX.md) | setting up the simulation stack on a Linux machine |
| [`docs/SETUP_WSL.md`](docs/SETUP_WSL.md) | the same on Windows + WSL2 (tested) |

## Main findings so far

- The RL reward used for DSRL/Recap gives **+50 for inserting into the wrong port** (the scorer gives −12);
  10 of the 15 logged insertions were wrong-port, all rewarded.
- X-VLA doesn't stop short of the port: it ends 2-4 cm **beside** it. The current reward pays very little for
  that lateral correction; the recommended reward pays ~11× more.
- DSRL's flat learning curve isn't a reward artefact: X-VLA barely changes its actions with its input noise.

## Layout

```
reward_analysis/   reward_features.py (scorer mirror, per chunk), evaluate_reward.py, compare_replica.py,
                   check_wrong_port.py, REPORT.md, results/ (CSV + PNG)
scripts/           fetch_rollouts.py (download rollout logs without images)
docs/              STATUS.md, SETUP_LINUX.md, SETUP_WSL.md
```
