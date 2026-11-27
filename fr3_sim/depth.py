"""センサカメラの深度。RGB と同じ画素に揃い、視線方向の距離（メートル）を返す。"""

from __future__ import annotations

import numpy as np

from fr3_sim.duo import DEPTH_RANGE_M


def _mask(depth: np.ndarray, camera: str) -> np.ndarray:
    near, far = DEPTH_RANGE_M[camera]
    invalid = ~np.isfinite(depth) | (depth < near) | (depth > far)
    depth = np.array(depth, dtype=np.float32, copy=True)
    depth[invalid] = 0.0
    return depth


def render_color_and_depth(renderer, data, camera: str):
    """同じ視点の RGB と深度。深度の 0 は無効。"""
    renderer.update_scene(data, camera=camera)
    color = np.array(renderer.render(), copy=True)
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    return color, _mask(depth, camera)


def render_depth(renderer, data, camera: str) -> np.ndarray:
    """範囲外と非数は 0。0 は無効。"""
    _, depth = render_color_and_depth(renderer, data, camera)
    return depth


def sample_depth(depth: np.ndarray, uv: tuple[float, float]) -> float:
    """正規化座標の画素を読む。画面外は 0。"""
    height, width = depth.shape
    column = int(round(uv[0] * width - 0.5))
    row = int(round(uv[1] * height - 0.5))
    if column < 0 or row < 0 or column >= width or row >= height:
        return 0.0
    return float(depth[row, column])
