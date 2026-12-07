"""RunResidualRL with the recommended reward (reward_analysis/REPORT.md §4) instead of Ibraheem's.

Subclass of ibraheem-111/eee598-aic policy/aic_smolvla/RunResidualRL.py @ e83ad59 (his repo untouched).
`insert_cable` is his method copied unchanged except the reward lines (marked "REC"):

    r = ΔΦ_tier3 + ΔΦ_align + ΔΦ_far − 12 once cumulative time over 20 N exceeds 1 s
        + at the last chunk, if Φ_tier3 > 0: duration (0-12) + efficiency (0-6)

computed by reward_analysis/reward_features.py (the same functions as the offline analysis: Spearman 0.86 with
the official score on 216 eval episodes). Differences from his reward: no +50 for a wrong-port insertion (Φ_tier3 =
−12 there, +75 for the correct port), no −10 for a safety stop, force as time over 20 N (summed every action step,
force change from the start of the trial, as the offline replica) instead of −0.5 per chunk over 20 N. Not included:
the jerk bonus (0-6, needs 500 Hz velocity) and the off-limit contact term (−24, not observable online).
Everything the agent sees (actor/critic inputs, privileged state) is unchanged.

    run with RL_POLICY=aic_dsrl.RunRecReward and this folder on PYTHONPATH (dsrl/rl_train_bound.sh does both).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from aic_smolvla import contract, transport
from aic_smolvla.recording import EpisodeRecorder
from aic_smolvla.RunResidualRL import RunResidualRL

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "reward_analysis"))
import reward_features as rf  # noqa: E402


class RunRecReward(RunResidualRL):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        self._event = None

    def _on_insertion(self, msg):
        self._inserted = True
        self._event = msg.data

    def _kind(self, task):  # 'correct' / 'wrong' / None, as reward_features.insertion_kind
        if not self._event:
            return None
        tok = [s for s in self._event.split("/") if s]
        return "correct" if tok[:2] == [task.target_module_name, task.port_name] else "wrong"

    def insert_cable(self, task, get_observation, move_robot, send_feedback, **kwargs) -> bool:
        prompt = contract.task_prompt(task)
        fields = contract.task_fields(task)
        port_type = fields.get("port_type")
        run_for = self.max_seconds
        if task.time_limit:
            run_for = min(run_for, max(1.0, float(task.time_limit) - 5.0))
        transport.request(self.conn, {"cmd": "reset"})
        self._inserted = False
        self._event = None
        if self.record_root:
            self._recorder = EpisodeRecorder(self, get_observation, self.record_root, task, "smolvla_rl").start()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_rl_{task.id or 'task'}.jsonl"
        period = 1.0 / self.hz
        t_start = self.time_now()
        elapsed = lambda: (self.time_now() - t_start).nanoseconds * 1e-9

        obs_msg = None
        while obs_msg is None:
            obs_msg = get_observation()
            if obs_msg is None:
                self.sleep_for(0.05)
        start_state = self._tcp_and_force(obs_msg)
        priv, d = self._wait_priv(task, start_state[0])
        d0, d_min, ret, reward, steps, stop_reason, force_steps = d, d, 0.0, 0.0, 0, None, 0
        # REC: state of the recommended reward
        priv_prev, over_cum, force_hit, path, tcp_prev = None, 0.0, False, 0.0, np.asarray(start_state[0])
        sim_now = lambda: self.time_now().nanoseconds * 1e-9
        cmds, steps_log = [], []
        log = open(log_path, "w")
        log.write(json.dumps({"event": "start", "task": prompt, "d0": d0, "eval": self.eval_mode,
                              "reward": "recommended"}) + "\n")
        try:
            while elapsed() < run_for and not stop_reason and not self._inserted:
                obs = contract.observation_to_numpy(obs_msg)
                reply = transport.request(self.conn, {
                    "cmd": "rl_act", "obs": obs, "task": prompt, "task_fields": fields, "priv": priv,
                    "reward": reward, "t_frac": min(1.0, elapsed() / run_for),
                    "exec_steps": self.exec_steps, "deterministic": self.eval_mode,
                    "zero_residual": self.zero_residual})
                if "error" in reply:
                    raise RuntimeError(f"server error: {reply['error']}")
                for action in reply["actions"][: self.exec_steps]:
                    tick = elapsed()
                    latest = get_observation()
                    stop_reason = latest is not None and self._guard(latest, start_state)
                    if latest is not None:  # REC: force time over 20 N and TCP path, every action step
                        tcp_k, force_k = self._tcp_and_force(latest)
                        if float(np.linalg.norm(np.asarray(force_k) - np.asarray(start_state[1]))) > rf.FORCE_LIMIT:
                            over_cum += period
                        path += float(np.linalg.norm(np.asarray(tcp_k) - tcp_prev))
                        tcp_prev = np.asarray(tcp_k)
                    if stop_reason or self._inserted:
                        break
                    twist = contract.clip_twist(action, self.max_lin, self.max_ang)
                    move_robot(motion_update=self._twist_update(twist))
                    cmds.append((sim_now(), *np.asarray(twist, np.float64)[:6]))
                    if elapsed() >= run_for:
                        break
                    remaining = period - (elapsed() - tick)
                    if remaining > 0:
                        self.sleep_for(remaining)
                steps += 1
                obs_msg = get_observation() or obs_msg
                tcp, force = self._tcp_and_force(obs_msg)
                priv, d_new = self._priv(task, tcp)
                over = float(np.linalg.norm(force - start_state[1])) > self.force_limit
                force_steps += over
                # REC: recommended reward instead of 100·Δd − 0.5·over + 50·inserted − 10·stop
                kind = self._kind(task) if self._inserted else None
                reward, force_hit = rf.chunk_reward(priv_prev, priv, d0, port_type, kind, over_cum, force_hit)
                last = bool(self._inserted or stop_reason or elapsed() >= run_for)
                phi = rf.tier3_potential(priv, d0, port_type, kind)
                if last and phi > 0:
                    reward += (rf._lin(rf.DUR_SCORE, 0.0, rf.DUR_MAX, rf.DUR_MIN, elapsed())
                               + rf._lin(rf.EFF_SCORE, 0.0, 1.0 + d0, d0, path))
                priv_prev = priv
                d, d_min, ret = d_new, min(d_min, d_new), ret + reward
                steps_log.append({"sim_t": sim_now(), "d": d, "reward": reward, "priv": priv.tolist(),
                                  "tcp_pose": obs_msg and contract.state_to_numpy(obs_msg)[:7].tolist(),
                                  "terminal": bool(self._inserted or stop_reason),
                                  "phi_tier3": phi, "force_over_s": over_cum, "insertion": kind})
                log.write(json.dumps({"event": "step", "t": round(elapsed(), 2), "d": round(d, 4),
                                      "reward": round(reward, 3), "residual": np.round(reply["residual"], 4).tolist()}) + "\n")
                send_feedback(f"rl step {steps} d={d * 100:.1f} cm")
        finally:
            move_robot(motion_update=self._twist_update(np.zeros(contract.ACTION_DIM)))
            summary = {"task": prompt, "port_type": fields.get("port_type"), "steps": steps,
                       "return": round(ret, 3), "d0": round(d0, 4), "d_final": round(d, 4),
                       "d_min": round(d_min, 4), "inserted": self._inserted, "force_steps": force_steps,
                       "safety_stop": stop_reason or None, "sim_seconds": round(elapsed(), 1),
                       "zero_residual": self.zero_residual,
                       "reward": "recommended", "insertion": self._kind(task), "force_over_s": round(over_cum, 2)}
            reply = transport.request(self.conn, {
                "cmd": "rl_end", "reward": reward, "priv": priv, "summary": summary,
                "terminal": bool(self._inserted or stop_reason), "deterministic": self.eval_mode})
            log.write(json.dumps({"event": "end", **summary, "agent": reply.get("entry")}) + "\n")
            log.close()
            self.get_logger().info(f"RunRecReward done: {summary}")
            if self._recorder:
                folder, _ = self._recorder.stop(summary)
                self._recorder = None
                c = np.asarray(cmds, np.float64).reshape(-1, 7)
                np.savez_compressed(folder / "rl_commands.npz", t=c[:, 0], twist=c[:, 1:])
                (folder / "rl_steps.json").write_text(json.dumps({"summary": summary, "steps": steps_log}))
        return True
