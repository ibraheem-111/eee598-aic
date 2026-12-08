# EEE 598 · SmolVLA + DSRL on the AI for Industry Challenge

Course project for EEE 598 (RL for Robotics). We use the
[Intrinsic AI for Industry Challenge](https://www.intrinsic.ai/events/ai-for-industry-challenge) (AIC)
cable-insertion task as the benchmark: a robot arm that already holds a cable plug must insert it
into a port on a randomized task board.

**Approach**
1. **Imitation:** record demonstrations with AIC's `CheatCode` policy and fine-tune
   [SmolVLA](https://huggingface.co/lerobot/smolvla_base) on them.
2. **RL:** improve the fine-tuned SmolVLA with DSRL, training a small RL policy that picks the noise
   fed into SmolVLA's flow-matching action head instead of changing SmolVLA's weights.
3. **Train in Isaac Lab, evaluate in Gazebo:** Isaac Lab (`AIC-Task-v0`) for fast RL; the official
   Gazebo `aic_eval` scorer for results (3 trials, 100 points each).
4. **DSRL runs, reward audit and seeded evaluation on X-VLA:** see [Chinmay's contribution](#chinmays-contribution).

## Layout

```
eee598-aic/
├── policy/        aic_smolvla: SmolVLA inference server + RunSmolVLA aic_model policy
├── training/      SmolVLA fine-tuning and DSRL training in Isaac Lab
├── rl/dsrl/       Chinmay's DSRL runs, reward audit/fix and seeded paired evaluation (rl/dsrl/README.md)
├── scripts/       setup.sh, sync_skills.sh and other helpers
├── .claude/skills/ Isaac Lab / Isaac Sim agent skills, pinned (see .claude/skills/SOURCE.md)
├── docs/          notes, results, figures for the report
├── external.lock  third-party repos pinned to the commits we use
├── external/      (not in git) links to the AIC, Isaac Lab and LeRobot checkouts
├── data/          (not in git) demos (raw + LeRobot dataset), trial configs, Gazebo results
└── outputs/       (not in git) checkpoints, training logs
```

Only our own code goes in this repo. Large files (datasets, checkpoints) go on the Hugging Face Hub,
which LeRobot reads and writes directly.

**How to run everything, where data is stored, and how to share it: [`docs/RUNBOOK.md`](docs/RUNBOOK.md).**

## Setup

**Machine:** Ubuntu 24.04, NVIDIA GPU (8 GB+ VRAM, 12 GB on the dev machine), 32 GB RAM.

1. System prerequisites, in this order (full walkthrough in the team's AIC Workstation Setup guide):
   NVIDIA driver 580, Docker Engine, NVIDIA Container Toolkit, Distrobox, Pixi **0.67.2**
   (newer Pixi breaks AIC's build), uv.
2. Install Isaac Lab natively in a uv venv named `env_isaaclab` inside the Isaac Lab checkout
   (Isaac Sim 5.1). See the
   [Isaac Lab pip install guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html).
3. Install LeRobot with SmolVLA in its own venv:
   ```bash
   cd ~/lerobot && uv venv && source .venv/bin/activate && uv pip install -e ".[smolvla]"
   ```
4. Link everything together (clones any missing repo at the pinned commit):
   ```bash
   ./scripts/setup.sh
   ```
5. AIC's own Gazebo environment:
   ```bash
   cd external/aic && pixi install
   export DBX_CONTAINER_MANAGER=docker
   docker pull ghcr.io/intrinsic-dev/aic/aic_eval:latest
   distrobox create -r --nvidia -i ghcr.io/intrinsic-dev/aic/aic_eval:latest aic_eval
   ```

## Running

**Gazebo scorer** (terminal 1, then terminal 2 within 30 s):
```bash
scripts/run_sim.sh            # add gazebo_gui:=false launch_rviz:=false for headless
```
`run_sim.sh` runs the `aic_eval` container through docker (no sudo) and waits for distrobox's
NVIDIA setup to finish first; otherwise Gazebo silently renders on the CPU at ~2% real time.
```bash
cd external/aic
pixi run ros2 run aic_model aic_model --ros-args -p use_sim_time:=true -p policy:=aic_example_policies.ros.WaveArm
```
Use `ground_truth:=true` and `policy:=aic_example_policies.ros.CheatCode` for the demo generator.
Scores land in `data/aic_results/scoring.yaml`.

**SmolVLA policy** (see `policy/README.md`):
```bash
scripts/run_smolvla_server.sh [checkpoint]   # LeRobot venv, GPU
scripts/run_sim.sh                           # simulator
scripts/run_smolvla_policy.sh                # aic_model + RunSmolVLA, within 30 s
scripts/e2e_smolvla_test.sh [checkpoint]     # or all three, headless, logs in outputs/e2e/
```

**Isaac Lab** (keyboard teleop of the AIC task):
```bash
cd external/IsaacLab && source env_isaaclab/bin/activate
python aic/aic_utils/aic_isaac/aic_isaaclab/scripts/teleop.py \
  --task AIC-Task-v0 --num_envs 1 --teleop_device keyboard --enable_cameras
```

## Chinmay's contribution

Chinmay Prashanth's part of the project, in [`rl/dsrl/`](rl/dsrl/README.md) (developed in its own repository and
added here with its history; that history, with private material removed, is also on the `dsrl-standalone` branch). It builds on the pipeline
above (X-VLA checkpoints, the policy server and its DSRL noise mode, the SAC agent, `scripts/rl_train.sh`, RECAP) and
doesn't change it.

**Links**
- Code in this repo: [`rl/dsrl/`](rl/dsrl/README.md), merged in [PR #2](https://github.com/ibraheem-111/eee598-aic/pull/2)
- Standalone history: [`dsrl-standalone` branch](https://github.com/ibraheem-111/eee598-aic/tree/dsrl-standalone)
- Integration branch: [`integrate-dsrl`](https://github.com/ibraheem-111/eee598-aic/tree/integrate-dsrl)
- Trained agents (18, weights only): [`chin1707/eee598-dsrl-agents`](https://huggingface.co/chin1707/eee598-dsrl-agents) on Hugging Face

- **DSRL with independent seeds:** a SAC actor picks X-VLA's 30 × 20 start noise within ±1.5 (and ±5) and X-VLA stays
  frozen; 18 agents over four settings, 3–6 seeds each
  ([`chin1707/eee598-dsrl-agents`](https://huggingface.co/chin1707/eee598-dsrl-agents)).
- **Reward audit and fix:** the RL reward paid +50 for an insertion into any port; the official scorer gives +75 for
  the target port and −12 for a wrong one. In the 380 logged RECAP rollouts, 10 of the 15 insertions were into the
  wrong port. The recommended reward mirrors the scorer's terms.
- **Seeded, paired evaluation:** the base is re-run in every batch on the same 12 held-out boards × 3 runs, methods are
  pooled over training seeds, and the 95% CI comes from a paired bootstrap over boards (`rl/dsrl/dsrl/paired.py`).
- **RECAP checks:** round 1 retrained with 3 seeds, and RECAP relabelled with the recommended reward.
- **Diagnostics:** how far X-VLA's output moves with its noise, where failed episodes end, and why the SAC learner
  diverges.

Results, with what each number covers: [`rl/dsrl/README.md`](rl/dsrl/README.md#results). No pre-registered comparison
against the base has a CI above zero; two are below zero (original reward, ±5).

### Reproducing the results

The seeded comparisons come from per-episode CSVs in `rl/dsrl/reward_analysis/results/`.
```bash
cd rl/dsrl && uv venv --python 3.12 && uv pip install -r requirements.txt && cd ../..
scripts/run_dsrl_eval.sh table          # recompute the 10 paired comparisons (no simulator)
```
A new evaluation batch in Gazebo (base and agents in the same batch, 12 boards × 3 runs each, then the comparison):
```bash
hf download muhammad-ibraheem/xvla-aic-v4 --local-dir outputs/train/xvla-aic-v4
hf download muhammad-ibraheem/aic-port-detector --local-dir data/hf_models/aic-port-detector
hf download chin1707/eee598-dsrl-agents --local-dir data/dsrl_agents
scripts/run_dsrl_eval.sh batch <batch_name> 3 <agent>...   # e.g. dsrl-xvla-b1.5-rec-s0 ... -s5
```
Training a DSRL agent: `rl/dsrl/dsrl/run_dsrl.sh` (original reward), `run_rec.sh` (recommended reward); see
`rl/dsrl/README.md`.

## Versions

| Component | Version |
|---|---|
| NVIDIA driver / CUDA | 580.178.04 / 13.0 |
| Isaac Sim / Isaac Lab | 5.1.0 / 2.3.2 (`main` @ `b0542fe2d`, the version AIC was tested with) |
| AIC toolkit | `e914548` |
| LeRobot / PyTorch | `e0d50211` / 2.11.0+cu128 |
| SmolVLA base | `lerobot/smolvla_base`, 450M params, ~1 GB VRAM loaded |
| Pixi | 0.67.2 |

## Datasets and models (Hugging Face)

**Best model: [`xvla-recap-v2-20k`](https://huggingface.co/muhammad-ibraheem/xvla-recap-v2-20k)** (X-VLA + RECAP round 2,
20k steps): 1229 / 3600 over the 36 test trials, 2 full insertions, 2 failed trials. Use it unless you are reproducing a
specific experiment.

Reinforcement-learning methods used: RECAP (RL with Experience and Corrections via Advantage-conditioned Policies; Physical Intelligence et al., "π*0.6: a VLA That Learns From Experience", [arXiv:2511.14759](https://arxiv.org/abs/2511.14759), 2025), and DSRL (Wagenmaker et al., "Steering Your Diffusion Policy with Latent Space Reinforcement Learning", CoRL 2025).

Public under `muhammad-ibraheem`, grouped in the collection
[EEE 598 AIC cable insertion](https://huggingface.co/collections/muhammad-ibraheem/eee-598-aic-cable-insertion).
Datasets are LeRobot v3.0 (load with `LeRobotDataset("muhammad-ibraheem/<name>")`); models are the final
checkpoint of each run (download with `hf download muhammad-ibraheem/<name> --local-dir <dir>`, then serve with
`scripts/run_smolvla_server.sh <dir>`; the server reads local files next to the weights). Scores are on the
12 held-out trials (`data/configs/eval_s100_n12.yaml`, max 1200).

| Dataset | Contents |
|---|---|
| [aic-cheatcode-v1](https://huggingface.co/datasets/muhammad-ibraheem/aic-cheatcode-v1) | 256 CheatCode demos, 77k frames, actions from measured motion, 26-dim state |
| [aic-cheatcode-v1-context](https://huggingface.co/datasets/muhammad-ibraheem/aic-cheatcode-v1-context) | v1 with plain-words prompts and a target-port reference image |
| [aic-cheatcode-v2](https://huggingface.co/datasets/muhammad-ibraheem/aic-cheatcode-v2) | 256 demos, 41k frames: frozen tail trimmed, commanded actions (+ `action.pose`), force/torque (32-dim state) |
| [aic-cheatcode-v3](https://huggingface.co/datasets/muhammad-ibraheem/aic-cheatcode-v3) | v2 fixes on 427 demos, 69k frames |
| [aic-cheatcode-v4](https://huggingface.co/datasets/muhammad-ibraheem/aic-cheatcode-v4) | v2 fixes on 585 demos, 95k frames |
| [aic-cheatcode-v4-xvla](https://huggingface.co/datasets/muhammad-ibraheem/aic-cheatcode-v4-xvla) | v4 with X-VLA's 19-dim state (pose, velocities, force/torque) |
| [aic-cheatcode-v4-xvla-port](https://huggingface.co/datasets/muhammad-ibraheem/aic-cheatcode-v4-xvla-port) | v4 X-VLA state with the camera port estimate (20-dim) |
| [aic-recap-v1](https://huggingface.co/datasets/muhammad-ibraheem/aic-recap-v1) | RECAP round 1: 585 demos + 100 X-VLA rollouts, task text tagged `Advantage: positive/negative` |
| [aic-recap-v2](https://huggingface.co/datasets/muhammad-ibraheem/aic-recap-v2) | RECAP round 2: 585 demos + 360 rollouts |
| [aic-recap-rollouts](https://huggingface.co/datasets/muhammad-ibraheem/aic-recap-rollouts) | 380 raw recorded rollouts (frames, commands sent, per-second true distance and reward), tar files of 20 |

| Model | Trained on | Steps | Score | Inserted |
|---|---|---|---|---|
| [smolvla-aic-v1](https://huggingface.co/muhammad-ibraheem/smolvla-aic-v1) | v1 | 15k | 351 | 0 |
| [smolvla-aic-v1-context](https://huggingface.co/muhammad-ibraheem/smolvla-aic-v1-context) | v1-context | 15k | 337 | 0 |
| [smolvla-aic-v2](https://huggingface.co/muhammad-ibraheem/smolvla-aic-v2) | v2 | 40k | 272 | 0 |
| [smolvla-aic-v3](https://huggingface.co/muhammad-ibraheem/smolvla-aic-v3) | v3 | 40k | 272 | 1 partial |
| [act-aic-v3](https://huggingface.co/muhammad-ibraheem/act-aic-v3) | v3 | 50k | 268 | 0 |
| [xvla-aic-v4](https://huggingface.co/muhammad-ibraheem/xvla-aic-v4) | v4 (19-dim state) | 60k | 327 | 1 partial (2 full on other sets) |
| **[xvla-recap-v2-20k](https://huggingface.co/muhammad-ibraheem/xvla-recap-v2-20k) (best)** | v4 demos + 360 rollouts (2 RECAP rounds) | 20k (from xvla-recap-v1) | 393 | 1 full (**1229** and 2 full over 36 trials) |
| [xvla-recap-v1](https://huggingface.co/muhammad-ibraheem/xvla-recap-v1) (previous best) | v4 demos + 100 X-VLA rollouts (advantage-tagged) | 20k (from xvla-aic-v4) | 368 | 1 full (**1163** and 2 full over 36 trials) |
| [xvla-recap-v2](https://huggingface.co/muhammad-ibraheem/xvla-recap-v2) | v4 demos + 360 rollouts | 40k (from xvla-recap-v1) | 291 | 0 (949 over 36 trials; overtrained, see the 20k checkpoint) |
| [xvla-port-v4](https://huggingface.co/muhammad-ibraheem/xvla-port-v4) | v4 with camera port estimate | 30k (from xvla-aic-v4) | 241 | 0 (896 over 36 trials) |
| [aic-rl-agents](https://huggingface.co/muhammad-ibraheem/aic-rl-agents) | residual SAC (SmolVLA v3, X-VLA) and DSRL agents + training logs | 280-300 episodes each | | |
| [aic-port-detector](https://huggingface.co/muhammad-ibraheem/aic-port-detector) | port labels from v4 demos | 6 epochs | 1.1 mm median 3D error | (perception only) |

## Progress log

| Date | Milestone |
|---|---|
| 2026-09-29 | Workstation set up: driver 580, Docker + NVIDIA Container Toolkit, Distrobox, Pixi 0.67.2 |
| 2026-09-29 | Gazebo scorer runs. WaveArm baseline: 3 / 300 (validity point only) |
| 2026-09-29 | Isaac Lab installed natively; Ant RL example trained; `AIC-Task-v0` registered |
| 2026-10-13 | SmolVLA loads on the RTX 5070 (450M params, ~1 GB VRAM) |
| 2026-10-13 | Project repo created; single AIC checkout shared by Gazebo and Isaac Lab |
| 2026-10-14 | Isaac Lab 3.0 EA trial in `~/IsaacLab-3`: installs and AIC task ports, but verdict is wait (see `docs/isaaclab3_trial.md`) |
| 2026-10-14 | SmolVLA pipeline runs end to end in Gazebo (`policy/`): server + RunSmolVLA policy, safety stops, sim-time pacing |
| 2026-10-14 | Gazebo GPU rendering fixed (was silently CPU-rendering at ~2% real time) |
| 2026-10-14 | CheatCode demo recording + randomized trial configs + LeRobot conversion; first batch 6/6 inserted (553/600); ~300-demo run started |
| 2026-10-14 | Bare SmolVLA run recorded on video (`docs/media/2026-10-14_baseline/`); team runbook in `docs/RUNBOOK.md` |
| 2026-10-14 | 306 CheatCode demos recorded (256 inserted) → LeRobot dataset `data/demos/lerobot/aic_cheatcode` (77k frames) |
| 2026-10-14 | Third-person sample videos: bare SmolVLA 29/600 vs CheatCode 414/600 on the same 6 trials (`docs/media/2026-10-14_smolvla_base_behavior/`) |
| 2026-10-26 | Fine-tuned SmolVLA (15k steps): 351/1200 on 12 held-out trials, 0 inserted, ends ~6 cm from the port; plain-words + port-image context: 337, no gain |
| 2026-10-26 | Comparison videos (`docs/media/before_vs_after_training.mp4`, `without_vs_with_context.mp4`) via `scripts/compare_observer_video.py` |
| 2026-10-27 | Found ~55% of every demo is the arm frozen after the plug seats (zero-action labels). Dataset v2 (`aic_cheatcode_v2`, 41k frames): tail trimmed 1 s after rest, actions from CheatCode's commanded poses, wrist force/torque in the state (32) |
| 2026-10-27 | SmolVLA on v2 (40k steps): 272/1200, 0 inserted, median 7 cm. No longer freezes early but pushes in the wrong place (4 force stops): lateral port localization is the bottleneck |
| 2026-10-27 | 200 more CheatCode demos (seeds 14–21, 171 inserted) → 427 usable demos |
| 2026-10-28 | SmolVLA on v3 (427 demos, 69k frames, 40k steps): 272/1200 with the **first partial insertion** (held-out trial 4, SC port, 1 cm from seated, 57 pts; `docs/media/ft_v3_trial4_partial_insertion.mp4`). Two trials ended within 5 s at -11 each after a 30+ cm jump faster than the policy's 6 cm/s cap |
| 2026-10-28 | SmolVLA v3 with the 30 N force stop off: 222/1200; trial 4 still stops 1 cm short, extra pushing costs force penalties, so the stop stays |
| 2026-10-28 | ACT baseline from scratch on v3 (52M params, 50k steps, 75 min; `scripts/train_act.sh`, served by the same server): 268/1200, 0 inserted, median 8.5 cm, two trials at 2 cm |
| 2026-10-28 | v3 on 12 new boards (seed 101): 223, 0 inserted; on 12 of its own training boards: 235 (227 with third-person cameras), 0 inserted, so not a generalization gap. Third-person videos: `docs/media/2026-10-28_v3_*` |
| 2026-10-28 | 225 more demos (seeds 22–30) → 731 recorded, 585 inserted → `aic_cheatcode_v4` (95k frames). Datasets and checkpoints public on Hugging Face (see above) |
| 2026-11-10 | Coverage test (`outputs/rl/coverage_v3`, true distances logged by `RunResidualRL` with the residual off): 8 runs per board differ by ~0.5 cm; median closest 5.4 cm, never under 2 cm, so noise steering (DSRL) has little to work with. The AIC engine fails its end-of-run scoring after ~70 trials in one session (corrupt bag), so long runs are split |
| 2026-11-11 | Residual asymmetric SAC (`policy/aic_smolvla/rl_agent.py`, `scripts/rl_train.sh`), 280 episodes on random boards: return 3 → 10, force-over-20 N steps 5.8 → 1.7/episode, median closest 4.6 cm. Deterministic on held-out seed 100: 238 vs 272 for SmolVLA alone, 0 inserted (closer on 4 trials, lost the partial insertion). The actor has no port information, so it learns global habits only |
| 2026-11-11 | Port visibility check (`scripts/check_port_visibility.py`): projected port lands on the target in all three cameras; visible in >=2 cameras from 30% of the approach. Labels for all 585 demos (`scripts/make_port_labels.py`) |
| 2026-11-11 | Target-conditioned port detector (`scripts/train_port_detector.py`) on held-out boards: 76% recall, 0.56 px median error, triangulated 3D error 1.1 mm median (74% under 2 mm, 91% under 5 mm) |
| 2026-11-11 | X-VLA (0.9B, full fine-tune incl. vision, `scripts/train_xvla.sh`) on v4: 327 / 364 / 361 on seed 100 / seed 101 / training boards (SmolVLA v3: 272 / 223 / 227). **First full insertions**: 2 full + 1 partial in 36 trials, all SFP (`docs/media/xvla_full_insertion_s101_trial8.mp4`) |
| 2026-11-12 | X-VLA fine-tuned with the camera port estimate in its state (`scripts/add_port_state.py`, `policy/aic_smolvla/port_estimator.py`): 896 vs 1052 over the 36 test trials, 1 partial vs 2 full + 1 partial. On unseen boards the estimate is wrong (>3 mm, p90 45 mm) in ~1 in 6 frames, likely a look-alike port |
| 2026-11-12 | Residual asymmetric SAC on X-VLA, camera port estimate in the actor input, 280 episodes (seeds 400-414): deterministic 340 / 326 / 345 = 1011 vs 1052, 1 full insertion (94 pts, best single trial) vs 2 full + 1 partial. Ends closer more often, no better at the final insertion. Startup race fixed (policy node now starts before the simulator) |
| 2026-11-14 | X-VLA coverage test (12 boards x 8 runs): best-of-8 within 1 cm on 2/12 boards (one insertion), within 2 cm on 4/12; spread best vs typical 1.4 cm (SmolVLA 0.5 cm). Noise input for X-VLA added to the server |
| 2026-11-15 | DSRL on X-VLA (`--rl-mode noise`: SAC picks the 30x20 start noise, +-1.5 sd, camera port estimate in the actor), 300 episodes (seeds 500-514): flat training curve; deterministic 382 / 281 / 414 = 1077 vs 1052 for X-VLA, 1 full + 2 partial insertions vs 2 full + 1 partial. Within noise |
| 2026-11-15 | RECAP (RL with Experience and Corrections via Advantage-conditioned Policies; Physical Intelligence et al., "π*0.6: a VLA That Learns From Experience", [arXiv:2511.14759](https://arxiv.org/abs/2511.14759), 2025): advantage-conditioned fine-tuning; `scripts/build_recap_dataset.py`): 120 recorded X-VLA rollouts with true rewards, cross-fitted privileged value function (corr 0.20 with returns), top 30% chunks + insertions tagged "Advantage: positive", plus 585 demos; X-VLA fine-tuned 20k steps, asks for "positive" at test time. **368 / 348 / 447 = 1163** vs X-VLA 1052 (DSRL 1077, residual 1011); 2 full insertions (`docs/media/recap_full_insertion_*.mp4`), fewer failed trials |
| 2026-11-15 | Parallel simulator environments (`scripts/sim_entrypoint.sh`, `scripts/rl_parallel.sh`): several Gazebo instances in one container, isolated by Zenoh port, ROS domain and Gazebo partition; 2 environments collect ~2x faster. `scripts/remote_collect.sh` + `docs/REMOTE_COLLECTION.md` for collecting on a teammate's GPU |
| 2026-11-16 | RECAP round 2: 260 more rollouts from the round-1 model (2 environments), 380 rollouts total (15 insertion chunks, value corr 0.55), 40k steps from round 1: **949** (291 / 321 / 337), 0 insertions, worse than round 1 (1163). Likely the rollout-heavy mix (rollouts ~2:1 over demos, "positive" = top 30% of mediocre behaviour) and/or overtraining. Round 1 remains the best model |
| 2026-11-22 | RECAP round 2 at 20k steps: **1229** (393 / 409 / 427), 2 full insertions, only 2 trials under 15 points; the 40k checkpoint (949) was overtrained. New best model, `xvla-recap-v2-20k` |
| next | RECAP round 3 with checkpoint selection (evaluate every 10k), demos as the majority; larger evaluation and success rates by port type (SFP ~3%, SC ~0%) |
