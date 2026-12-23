"""Per-episode phase metrics for observe_and_pickup, recorded by eval_policy_client.py.

A binary success says nothing about why an episode failed. This tracker splits it into
  phase 1 (matching): which candidate the policy went for first
  phase 2 (pickup):   whether it then lifted the target (env.check_success)

It is called once per control step with the live env and reads only ground-truth sim state
(candidate poses, both gripper centres, gripper openings). Active only when the env has a
candidate list `object` and `target_object_idx` (observe_and_pickup), otherwise it records
nothing.

Definitions (gripper centre = endpose + 0.12 m along the gripper x-axis, the same TCP the
point_geom features use):
  approach   a gripper centre comes within APPROACH_M of a candidate's origin
  grasp      a gripper closes (opening < 0.2, robot.is_*_gripper_close) while its centre is
             within GRASP_M of a candidate; the nearest candidate is the grasped one
Recorded keys (prefix op_):
  op_first_approach_idx / _step / _arm   first candidate approached, or absent
  op_first_grasp_idx / _step / _arm      first candidate grasped, or absent
  op_min_dist                            closest gripper-centre distance per candidate (m)
  op_phase1_correct                      first approached (or grasped, if no approach) == target
  op_same_type_distractor                another candidate shares the target's model name
  op_target_shares_model_id              that distractor is the identical asset (model id too)
  op_modelnames, op_model_ids            the candidate assets in slot order
  op_trace (only with RMBENCH_OP_TRACE=1) per policy step: [target xyz, left tcp xyz, right tcp xyz,
                                         left gripper value, right gripper value], rounded to 4 decimals
"""
import os

import numpy as np

TCP_OFFSET = 0.12
APPROACH_M = 0.06
GRASP_M = 0.08


def _quat_wxyz_x_axis(q):
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])


def tcp(endpose7):
    e = np.asarray(endpose7, dtype=np.float64)
    return e[:3] + TCP_OFFSET * _quat_wxyz_x_axis(e[3:7])


class PickupPhaseTracker:
    def __init__(self, env):
        self.active = isinstance(getattr(env, "object", None), list) and getattr(env, "target_object_idx", None) is not None
        if not self.active:
            return
        self.n = len(env.object)
        self.min_dist = np.full(self.n, np.inf)
        self.approach = None   # (idx, step, arm)
        self.grasp = None
        self.step = 0
        self.trace = [] if os.environ.get("RMBENCH_OP_TRACE") == "1" else None

    def update(self, env):
        if not self.active:
            return
        self.step += 1
        pos = np.array([np.asarray(o.get_pose().p, dtype=np.float64) for o in env.object])
        for arm in ("left", "right"):
            c = tcp(env.get_arm_pose(arm))
            d = np.linalg.norm(pos - c, axis=1)
            self.min_dist = np.minimum(self.min_dist, d)
            j = int(np.argmin(d))
            if self.approach is None and d[j] < APPROACH_M:
                self.approach = (j, self.step, arm)
            closed = getattr(env.robot, f"is_{arm}_gripper_close")()
            if self.grasp is None and closed and d[j] < GRASP_M:
                self.grasp = (j, self.step, arm)
        if self.trace is not None:
            tgt = pos[int(env.target_object_idx)]
            row = [*tgt, *tcp(env.get_arm_pose("left")), *tcp(env.get_arm_pose("right")),
                   float(env.robot.get_left_gripper_val()), float(env.robot.get_right_gripper_val())]
            self.trace.append([round(float(v), 4) for v in row])

    def result(self, env):
        if not self.active:
            return {}
        tgt = int(env.target_object_idx)
        out = {"op_min_dist": [round(float(v), 4) for v in self.min_dist]}
        if self.trace is not None:
            out["op_trace"] = self.trace
        for key, ev in (("approach", self.approach), ("grasp", self.grasp)):
            if ev is not None:
                out[f"op_first_{key}_idx"], out[f"op_first_{key}_step"], out[f"op_first_{key}_arm"] = int(ev[0]), int(ev[1]), ev[2]
        first = self.approach or self.grasp
        out["op_phase1_correct"] = bool(first is not None and first[0] == tgt)
        names = list(getattr(env, "object_modelnames", []) or [])
        ids = list(getattr(env, "object_ids", []) or [])
        if len(names) == self.n:
            out["op_modelnames"] = [str(x) for x in names]
            out["op_same_type_distractor"] = any(names[i] == names[tgt] for i in range(self.n) if i != tgt)
            if len(ids) == self.n:
                out["op_model_ids"] = [int(x) for x in ids]
                out["op_target_shares_model_id"] = any(
                    names[i] == names[tgt] and ids[i] == ids[tgt] for i in range(self.n) if i != tgt)
        return out
