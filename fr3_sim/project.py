"""世界座標をカメラ画像の正規化座標へ落とす。

MuJoCo のカメラは自分の -Z を見る。+X が画像の右、+Y が画像の上。
"""

from __future__ import annotations

import numpy as np
import mujoco

from fr3_sim.scene import IMAGE_HEIGHT, IMAGE_WIDTH


def image_point(model: mujoco.MjModel, data: mujoco.MjData, camera: str, point: np.ndarray):
    """画面に入っていれば (u, v)。u, v は 0 から 1。入っていなければ None。"""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    rel = np.asarray(point, dtype=float) - data.cam_xpos[cam_id]
    local = data.cam_xmat[cam_id].reshape(3, 3).T @ rel
    if local[2] >= -1e-6:
        return None
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    fy = (IMAGE_HEIGHT / 2.0) / np.tan(fovy / 2.0)
    fx = fy * (IMAGE_WIDTH / IMAGE_HEIGHT)
    depth = -local[2]
    u = (IMAGE_WIDTH / 2.0 + fx * (local[0] / depth)) / IMAGE_WIDTH
    v = (IMAGE_HEIGHT / 2.0 - fy * (local[1] / depth)) / IMAGE_HEIGHT
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return None
    return float(u), float(v)


def plane_point(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: str,
    uv: tuple[float, float],
    z: float,
):
    """正規化座標の視線を、高さ z の水平面と交わらせる。交点がカメラの後ろなら None。"""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    fy = (IMAGE_HEIGHT / 2.0) / np.tan(fovy / 2.0)
    fx = fy * (IMAGE_WIDTH / IMAGE_HEIGHT)
    u, v = uv
    local = np.array(
        [
            (u * IMAGE_WIDTH - IMAGE_WIDTH / 2.0) / fx,
            (IMAGE_HEIGHT / 2.0 - v * IMAGE_HEIGHT) / fy,
            -1.0,
        ]
    )
    rotation = data.cam_xmat[cam_id].reshape(3, 3)
    direction = rotation @ local
    direction = direction / np.linalg.norm(direction)
    if abs(float(direction[2])) < 1e-6:
        return None
    origin = data.cam_xpos[cam_id]
    travel = (z - float(origin[2])) / float(direction[2])
    if travel <= 0.0:
        return None
    return origin + travel * direction


def depth_point(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: str,
    uv: tuple[float, float],
    depth: float,
):
    """正規化座標と視線方向の距離から世界座標を戻す。距離が無効なら None。"""
    if depth is None or not np.isfinite(depth) or depth <= 0.0:
        return None
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    fy = (IMAGE_HEIGHT / 2.0) / np.tan(fovy / 2.0)
    fx = fy * (IMAGE_WIDTH / IMAGE_HEIGHT)
    u, v = uv
    local = np.array(
        [
            (u * IMAGE_WIDTH - IMAGE_WIDTH / 2.0) / fx * depth,
            (IMAGE_HEIGHT / 2.0 - v * IMAGE_HEIGHT) / fy * depth,
            -depth,
        ]
    )
    rotation = data.cam_xmat[cam_id].reshape(3, 3)
    return data.cam_xpos[cam_id] + rotation @ local
