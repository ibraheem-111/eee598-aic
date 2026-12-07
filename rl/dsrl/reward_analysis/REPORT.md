# Reward analysis: AIC scorer terms as a dense RL reward

**Verdict: the current reward (`RunResidualRL.py`) is usable with changes.** One change is a must-fix (wrong-port
insertions earn the +50 bonus). A scorer-mirrored reward with an added alignment term is recommended
(definition below). The reward is **not** why the DSRL curve was flat: start-distance-adjusted return and final
distance show no improvement either. But the current reward also gives almost no signal for the lateral
alignment where X-VLA stalls, so it would have limited DSRL even with a noise-sensitive policy.

Data: all **380 recorded X-VLA rollouts** (`aic-recap-rollouts`: 120 Recap round 1 + 260 round 2, 18,649 chunks,
image files skipped while streaming), the **900 RL training-episode summaries** (`aic-rl-agents`: DSRL, residual
X-VLA, residual SmolVLA) and all **585 CheatCode demos** (`aic-cheatcode-v4`, state only).
Reproduce: `python reward_analysis/evaluate_reward.py --rollouts <dir> --agents <dir> --demos <dir>`.

## 1. Scorer terms (intrinsic-dev/aic @ e914548, `aic_scoring/src/ScoringTier2.cc`)

| Term | Function | Formula | When | Needs | Points |
|---|---|---|---|---|---|
| Validity | Tier 1 (`ScoringTier1.cc`) | policy loads, answers `InsertCable` | once | - | 0 / 1 |
| Full insertion | `ComputeTier3Score` | `/scoring/insertion_event` ns == target module/port → 75, else −12 | end | contact sensor in port (CablePlugin) | 75 / −12 |
| Partial insertion | `GetDistanceScore` | plug \|dx\|,\|dy\| < 5 mm of port and −10 mm < plug.z−port.z < entrance depth → 38…50, linear in depth | end state | plug, port, port-entrance TF (privileged) | 38–50 |
| Proximity | `GetDistanceScore` | 25 at d ≤ entrance depth → 0 at d ≥ entrance depth + d0/2 (d = plug-to-port-bottom distance) | end state | plug, port TF (privileged) | 0–25 |
| Duration | `GetTaskDurationScore` | 12 at ≤ 5 s → 0 at ≥ 60 s; only if Tier 3 > 0 | end | sim time | 0–12 |
| Smoothness | `GetTrajectoryJerkScore` | mean \|jerk\| (quadratic fit, 15 samples @ 500 Hz, speed > 1 cm/s); 6 at 0 → 0 at 50 m/s³; only if Tier 3 > 0 | end | TCP velocity (observable) | 0–6 |
| Efficiency | `GetTrajectoryEfficiencyScore` | path length: 6 at ≤ d0 → 0 at ≥ d0 + 1 m; only if Tier 3 > 0 | end | gripper TF (observable) | 0–6 |
| Force | `GetInsertionForceScore` | −12 if tared \|F\| > 20 N for > 1 s cumulative | end | wrist F/T (observable) | 0 / −12 |
| Off-limit contact | `GetContactsScore` | −24 if any contact with enclosure / task board | end | `/aic/gazebo/contacts/off_limit` (privileged) | 0 / −24 |

Entrance depths (asset SDFs): SC 15.64 mm, SFP 45.8 mm (both defined relative to the port link in the models the
board uses, `SC Port` and `NIC Card Mount`). Both ports are inserted straight down in all 585 demos
(last 1.5 cm of TCP motion: −z within 0.1%), so the scorer's world-frame box applies to both.

**Current reward vs scorer** (`RunResidualRL.py`, per ~1 s chunk):
`100·(d_prev − d)` + 50 on *any* insertion event − 0.5 per chunk with |ΔF| > 20 N − 10 on a safety stop.

| | Scorer | Current reward |
|---|---|---|
| Distance | proximity, saturates at the entrance; partial-insertion box needs x-y alignment | linear progress in cm, no saturation, no alignment term |
| Insertion | +75 correct, **−12 wrong port** | **+50 for any port** |
| Force | −12 once after > 1 s over 20 N | −0.5 per chunk over 20 N |
| Duration / smoothness / efficiency | up to 24 points, gated on Tier 3 > 0 | none |
| Contacts | −24 | none |
| Safety stop | (no term) | −10 |

## 2. What the logs contain

| Field | Rollouts (`rl_steps.json`, `data.npz`, `meta.json`) | Demos (LeRobot v4) |
|---|---|---|
| plug & port position (ground truth), d | per chunk | **no** |
| TCP pose, velocity | 10 Hz | 10 Hz |
| wrist wrench | 10 Hz (360 of 380) | 10 Hz |
| insertion event (with port name) | yes | all inserted |
| port-entrance TF | no (constant from SDF) | no |
| off-limit contacts | **no** | **no** |
| official per-episode score | **no** | no |

Recomputable: insertion (correct/wrong), partial, proximity, duration, efficiency, force. Approximate: smoothness
(10 Hz vs 500 Hz; at 10 Hz every episode scores ≈ 6/6, so the term is uninformative here). Not recomputable:
off-limit contact (−24), official score per episode.

## 3. Results

**Separation and agreement with the score** (`separation_auc.csv`, `correlations.csv`, `return_hist_by_outcome.png`)

| Return | AUC: partial/full insertion (17 of 380) | AUC: ends at port entrance (246) | Spearman vs scorer replica | Spearman vs start distance d0 |
|---|---|---|---|---|
| current | 0.68 | 0.75 | 0.37 | **0.51** |
| current / d0 | 0.73 | 0.81 | 0.43 | 0.33 |
| scorer-mirrored | 1.00* | 0.95* | 1.00* | −0.07 |
| recommended | 1.00* | 0.97* | 0.97 | −0.02 |

\* By construction: outcomes and replica come from the same scorer formulas. The meaningful numbers are the
current reward's: it tracks the score weakly and **tracks the start distance more than the outcome**, because
progress telescopes to `100·(d0 − d_final)`. For the logged rollouts the replica is checked only in aggregate:
28.8–29.2 points per trial vs the official 29.2 (X-VLA, 1052/36) and 32.3 (Recap v1, 1163/36). It's a rough check:
the rollouts are on training boards, and the replica has no contact term. Per episode, on one fresh X-VLA episode
run on WSL (`docs/SETUP_WSL.md`): replica 37.87 vs official 37.15 (Tier 3 25.00 vs 24.98, efficiency 5.89 vs 5.86,
smoothness 5.99 vs 5.31). The gap is the 10 Hz jerk estimate (0.12 vs 5.77 m/s³).

**Sparsity and scale** (`term_magnitudes.csv`, `term_shares.png`): nonzero in 85% (current), 76% (scorer) and
93% (recommended) of chunks. Progress is 82% of the current reward's magnitude, and the force term is
negligible (0.5 per chunk vs 1–30 for progress). In the scorer, the −12 force penalty fires in 0.2% of chunks and
doesn't swamp anything. Demos never exceed 20 N for > 1 s (1% exceed it briefly; median peak 9.6 N), so the
force term doesn't conflict with real insertions.

**The last centimetres** (`final_offset_lateral_vs_axial.png`, `final_plug_offset_by_port.csv`,
`reward_vs_distance_near_port.png`). X-VLA doesn't stall short of the port. SFP plugs end at the entrance height
(axial +43.5 mm vs the 45.8 mm entrance) but a median **23 mm to the side**; SC plugs end at port height and
**42 mm to the side**. Only 7% / 1.5% end inside the 5 mm box. So "median closest 4.6 cm" mostly measures the
port depth, and the remaining error is lateral. A 1 cm lateral correction at the stall point earns a median
**0.44** (current), 1.1 (scorer) and **4.8** (recommended) points. 63% of all chunks are stalled (|Δd| < 1 mm).

**Exploitability**

| Exploit | Current | Scorer-mirrored |
|---|---|---|
| Insert into the wrong port | **+50: 10 of the 15 logged insertions are wrong-port** (9 into the neighbouring SFP port, 2.3 cm away), all rewarded | −12 |
| Hover beside the port at entrance height | progress paid in full | 25/25 proximity outside the box (4,444 chunks) |
| Push into the card | 92 of 469 over-20 N chunks still net positive | −12 once (>1 s) |
| End early (safety stop) | −10 | duration bonus, if Tier 3 > 0 (32 of 65 stopped episodes) |

**Wrong-port check** (`check_wrong_port.py`, `wrong_port_check.json`, `wrong_port_frames.png`). Port naming is
consistent end to end. The instruction and `meta.json` name the target as `<module>/<port>`. The scorer compares the
insertion event's namespace with exactly that pair (`ComputeTier3Score`). The event comes from a TouchPlugin in the
NIC Card Mount, where namespace `sfp_port_0` is bound to `contact_collision_01` (x = 12.96 mm) and `sfp_port_1` to
`contact_collision_02` (x = −10.24 mm). Those match `sfp_port_0_link` (x = 12.95 mm) and `sfp_port_1_link`
(x = −10.25 mm) in the same model, so the touch sensor and the TF frame of each port coincide. Ground-truth TF agrees
on every logged insertion:

| Episode | Instruction / meta target | Insertion event | Final plug − target port (TF) |
|---|---|---|---|
| recap2 env0 `203854` | `nic_card_mount_0/sfp_port_0` | `/nic_card_mount_0/sfp_port_1` | 23.0 mm lateral, −0.9 mm axial |
| recap1 `111802` | `nic_card_mount_1/sfp_port_1` | `/nic_card_mount_1/sfp_port_0` | 22.9 mm lateral, −0.9 mm axial |
| recap2 env0 `203543` | `nic_card_mount_3/sfp_port_1` | `/nic_card_mount_1/sfp_port_0` | 79.9 mm lateral, −0.9 mm axial (another card) |
| all 5 correct | target | target | 0.3–0.7 mm lateral, −0.9 mm axial |
| all 10 wrong | target | other port | 22.8–23.6 mm (9), 79.9 mm (1); −0.9 to −1.0 mm axial |

The wrong-port plugs are fully seated (same −0.9 mm depth as the correct ones), exactly one port spacing away
(SDF: 23.2 mm). The wrist-camera frames at the insertion moment show the plug seated in an SFP cage. At 288×256 they
can't tell the two adjacent cages apart, so the TF offset is the evidence for which port. The 79.9 mm case's card
spacing isn't checkable from the SDF (card positions are randomized per trial).

Recap's dataset builder labels every insertion chunk "positive" from the same `inserted` flag. **In round 2,
most "positive" insertion examples were wrong-port insertions**, which is a plausible contributor to round 2
scoring worse than round 1.

**Per chunk** (one DSRL step): rewards vary between chunks (median within-episode SD 0.95 current, 2.0 scorer,
2.3 recommended). The stalled chunks still carry signal: SD 1.8 / 2.5 / 2.6.

**DSRL flat curve** (`rl_runs_d0_confound.csv`, `dsrl_curve_raw_vs_d0_adjusted.png`): d0 explains 30% of the DSRL
return variance. After removing it, the second half of training is lower than the first (−0.8 vs +0.8), and the
median final distance got worse (5.1 → 5.9 cm). The curve isn't hiding progress behind start-distance noise:
the policy did not improve.

## 4. Recommended reward (per chunk; `reward_features.chunk_reward`)

```
r = ΔΦ_tier3 + ΔΦ_align + ΔΦ_far − 12·[cumulative time over 20 N first exceeds 1 s]
    + at episode end, if Φ_tier3 > 0: duration (0–12) + efficiency (0–6) [+ smoothness 0–6, needs 500 Hz]
Φ_tier3 = scorer Tier 3 of the current state: 75 correct insertion, −12 wrong port, 38–50 partial, 0–25 proximity
Φ_align = 12 · max(0, 1 − lateral/3 cm), active when the plug is within entrance depth + 3 cm (axially)
Φ_far   = 10 · max(0, 1 − d/d0)
```
The return equals the official score (up to the contact term) plus the final alignment/progress potentials. It
removes the wrong-port bonus, makes lateral alignment worth ~11× more than now, and keeps a signal over the
first half of the approach where proximity is 0. Minimum fix to the current code instead: give the insertion
bonus only when the event's namespace matches `task.target_module_name/task.port_name` (−12 otherwise), and
exclude wrong-port chunks from Recap's positives.

## 5. Still needed from the sim (Ibraheem)

1. Record `/aic/gazebo/contacts/off_limit` (−24 term; not in any log).
2. Save each trial's `scoring.yaml` next to its episode, so the replica can be checked per episode, not only in aggregate.
3. For the smoothness term, log TCP velocity at the controller rate (500 Hz), or accept it as a constant.
