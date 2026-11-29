"""台本の専門家。把持点と置き点から関節目標を解き、余弦補間で再生する。

接触の前に全部の経路点を解く。接触中に逆運動学を1歩ずつ解くと、傾いた肩で腕が持ち上がらない。
"""

from __future__ import annotations

import numpy as np
import mujoco

from fr3_sim.duo import ACTIVE_ARM, apply_arm_qpos, arm_joints, pinch_site, set_arm_ctrl
from fr3_sim.ik import arm_dof_indices, arm_qpos, joint_limits, pinch_command
from fr3_sim.scene import GRIPPER_OPEN, HOME_Q

ABOVE = 0.12
GRIP = 220.0
SETTLE_STEPS = 400


def settle(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    for _ in range(SETTLE_STEPS):
        set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
        set_arm_ctrl(model, data, ACTIVE_ARM, HOME_Q, GRIPPER_OPEN)
        mujoco.mj_step(model, data)


def positions(model: mujoco.MjModel, data: mujoco.MjData, names) -> dict:
    found = {}
    for name in names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        found[name] = data.xpos[body_id].copy()
    return found


def waypoints(grasp: np.ndarray, place: np.ndarray) -> tuple:
    up = np.array([0.0, 0.0, ABOVE])
    low = np.array([0.0, 0.0, 0.004])
    return (
        ("approach", grasp + up, GRIPPER_OPEN, 3.0),
        ("descend", grasp, GRIPPER_OPEN, 2.0),
        ("close", grasp, GRIP, 1.2),
        ("lift", grasp + up, GRIP, 1.8),
        ("carry", place + up, GRIP, 3.0),
        ("lower", place + low, GRIP, 2.0),
        ("open", place + low, GRIPPER_OPEN, 0.8),
        ("retreat", place + up, GRIPPER_OPEN, 1.2),
    )


def recovery_waypoints(model: mujoco.MjModel, data: mujoco.MjData, grasp_now, place, holding: bool) -> tuple:
    """途中の状態から最後までの経路点。持っていれば運ぶところから、外していれば開いて掴み直す。"""
    full = waypoints(np.asarray(grasp_now, dtype=float), np.asarray(place, dtype=float))
    if holding:
        return full[4:]
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, pinch_site(ACTIVE_ARM))
    pinch = data.site_xpos[site_id].copy()
    release = ("release", pinch + np.array([0.0, 0.0, 0.06]), GRIPPER_OPEN, 1.0)
    return (release,) + full


def holding_target(model: mujoco.MjModel, data: mujoco.MjData, target: str, rest_z: float) -> bool:
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, pinch_site(ACTIVE_ARM))
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target)
    lifted = float(data.xpos[body_id][2]) > rest_z + 0.02
    near = float(np.linalg.norm(data.site_xpos[site_id] - data.xpos[body_id])) < 0.03
    return lifted and near


def solve(model: mujoco.MjModel, data: mujoco.MjData, points: tuple) -> list:
    """経路点ごとの左腕の関節目標。届かなければ SystemExit。"""
    joints = arm_joints(ACTIVE_ARM)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, pinch_site(ACTIVE_ARM))
    dofs = arm_dof_indices(model, joints)
    limits = joint_limits(model, joints)
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = 0
    mujoco.mj_forward(model, scratch)
    solved = []
    for name, target, gripper, duration in points:
        for _ in range(80):
            q_cmd = pinch_command(model, scratch, site_id, target, dofs, limits, joints=joints)
            apply_arm_qpos(model, scratch, ACTIVE_ARM, q_cmd)
            mujoco.mj_forward(model, scratch)
        err = float(np.linalg.norm(scratch.site_xpos[site_id] - target))
        if err > 0.03:
            raise SystemExit(f"{name} の逆運動学が届きません。誤差 {err:.3f} m")
        solved.append((name, arm_qpos(model, scratch, joints).copy(), gripper, duration))
    return solved


def play(model: mujoco.MjModel, data: mujoco.MjData, plan: list, target: str, on_step=None) -> dict:
    """関節目標を余弦補間で再生する。持ち上げは lift の終わりの高さ。"""
    joints = arm_joints(ACTIVE_ARM)
    right = arm_joints("right")
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target)
    rest_z = float(data.xpos[body_id][2])
    dt = float(model.opt.timestep)
    q_prev = arm_qpos(model, data, joints)
    lift_height = 0.0
    right_peak = 0.0
    max_z = rest_z
    step_index = 0
    for name, q_goal, gripper, duration in plan:
        nsteps = int(round(duration / dt))
        for i in range(nsteps):
            alpha = 0.5 - 0.5 * np.cos(np.pi * i / max(nsteps - 1, 1))
            q_cmd = q_prev * (1.0 - alpha) + q_goal * alpha
            set_arm_ctrl(model, data, ACTIVE_ARM, q_cmd, gripper)
            set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
            mujoco.mj_step(model, data)
            right_peak = max(right_peak, float(np.linalg.norm(arm_qpos(model, data, right) - HOME_Q)))
            max_z = max(max_z, float(data.xpos[body_id][2]))
            if on_step is not None:
                on_step(step_index, q_cmd, gripper)
            step_index += 1
        q_prev = q_goal
        if name == "lift":
            lift_height = float(data.xpos[body_id][2]) - rest_z
    return {"lift_height": lift_height, "right_peak": right_peak, "max_z": max_z}
