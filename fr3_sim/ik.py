"""ピンチサイトを目標位置・姿勢へ運ぶ、減衰付き逆運動学。"""

from __future__ import annotations

import numpy as np
import mujoco

from fr3_sim.scene import ARM_JOINTS


def arm_qpos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joints: tuple[str, ...] = ARM_JOINTS,
) -> np.ndarray:
    q = np.zeros(len(joints))
    for index, name in enumerate(joints):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        q[index] = data.qpos[model.jnt_qposadr[joint_id]]
    return q


def arm_dof_indices(
    model: mujoco.MjModel, joints: tuple[str, ...] = ARM_JOINTS
) -> np.ndarray:
    indices = []
    for name in joints:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        indices.append(int(model.jnt_dofadr[joint_id]))
    return np.asarray(indices, dtype=int)


def joint_limits(
    model: mujoco.MjModel, joints: tuple[str, ...] = ARM_JOINTS
) -> np.ndarray:
    limits = np.zeros((len(joints), 2))
    for index, name in enumerate(joints):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        limits[index] = model.jnt_range[joint_id]
    return limits


def pinch_command(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    target_pos: np.ndarray,
    dof_index: np.ndarray,
    limits: np.ndarray,
    rot_weight: float = 0.1,
    joints: tuple[str, ...] = ARM_JOINTS,
) -> np.ndarray:
    """指先を目標へ進め、指の向きを真下に保つ関節目標を返す。"""
    mujoco.mj_forward(model, data)
    pos_err = np.asarray(target_pos, dtype=float) - data.site_xpos[site_id]
    pos_norm = float(np.linalg.norm(pos_err))
    if pos_norm > 0.02:
        pos_err *= 0.02 / pos_norm
    current = data.site_xmat[site_id].reshape(3, 3)
    rot_err = np.cross(current[:, 2], np.array([0.0, 0.0, -1.0]))
    rot_norm = float(np.linalg.norm(rot_err))
    if rot_norm > 0.4:
        rot_err *= 0.4 / rot_norm
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    error = np.concatenate([pos_err, rot_weight * rot_err])
    jac = np.vstack([jacp, rot_weight * jacr])[:, dof_index]
    step = jac.T @ np.linalg.solve(jac @ jac.T + 0.005 * np.eye(6), error)
    step = np.clip(step, -0.08, 0.08)
    return np.clip(arm_qpos(model, data, joints) + step, limits[:, 0], limits[:, 1])
