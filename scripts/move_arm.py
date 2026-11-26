#!/usr/bin/env python3
"""FR3 を home → 作業台の上 → マーカー手前 → 持ち上げ → home と動かす。

言語指示はまだ使わない。関節目標の列で位置制御し、3台のカメラ映像を保存する。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="ウィンドウを開いて同じ動作を再生する。映像保存は行わない。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import numpy as np
    import mujoco

    from fr3_sim.scene import (
        CAMERA_NAMES,
        GRIPPER_CLOSED,
        GRIPPER_OPEN,
        HOME_Q,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        LOW_Q,
        PINCH_SITE,
        PRE_Q,
        apply_arm_qpos,
        build_model,
        set_ctrl,
    )

    segments = (
        (0.8, HOME_Q, GRIPPER_OPEN),
        (2.0, PRE_Q, GRIPPER_OPEN),
        (1.5, LOW_Q, GRIPPER_OPEN),
        (0.8, LOW_Q, GRIPPER_CLOSED),
        (1.5, PRE_Q, GRIPPER_CLOSED),
        (2.0, HOME_Q, GRIPPER_OPEN),
    )

    model = build_model()
    data = mujoco.MjData(model)
    apply_arm_qpos(model, data, HOME_Q)
    set_ctrl(model, data, HOME_Q, GRIPPER_OPEN)
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    timeline = _control_timeline(segments, dt)
    pinch_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PINCH_SITE)
    gripper_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robotiq_right_driver_joint")
    gripper_qadr = int(model.jnt_qposadr[gripper_joint])

    if args.viewer:
        _play_viewer(model, data, timeline, dt)
        return

    import imageio

    args.output.mkdir(parents=True, exist_ok=True)
    writers = {
        name: imageio.get_writer(args.output / f"{name}.mp4", fps=args.fps, codec="libx264", quality=7)
        for name in CAMERA_NAMES
    }
    renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    frame_interval = max(1, int(round((1.0 / args.fps) / dt)))
    pinch_trace = []
    gripper_trace = []
    preview = {}

    try:
        for step, (q, gripper) in enumerate(timeline):
            set_ctrl(model, data, q, gripper)
            mujoco.mj_step(model, data)
            pinch_trace.append(data.site_xpos[pinch_id].copy())
            gripper_trace.append(float(data.qpos[gripper_qadr]))
            if step % frame_interval != 0:
                continue
            for name, writer in writers.items():
                renderer.update_scene(data, camera=name)
                frame = renderer.render()
                writer.append_data(frame)
                if name not in preview and gripper >= 199.0:
                    preview[name] = frame.copy()
    finally:
        for writer in writers.values():
            writer.close()
        renderer.close()

    pinch = np.stack(pinch_trace)
    travel = float(np.linalg.norm(pinch.max(axis=0) - pinch.min(axis=0)))
    grip_span = float(max(gripper_trace) - min(gripper_trace))
    exploded = not np.isfinite(data.qpos).all() or not np.isfinite(pinch).all()

    preview_path = args.output / "preview.png"
    if len(preview) == len(CAMERA_NAMES):
        strip = np.concatenate([preview[name] for name in CAMERA_NAMES], axis=1)
        imageio.imwrite(preview_path, strip)

    print(f"pinch の移動範囲: {travel:.3f} m")
    print(f"グリッパ関節の変化: {grip_span:.3f} rad")
    print(f"終了時 pinch: {np.round(pinch[-1], 3)}")
    print(f"映像: {args.output}")

    if exploded or travel < 0.2 or grip_span < 0.05:
        raise SystemExit("腕かグリッパが期待どおり動いていません。")


def _control_timeline(segments, dt: float):
    import numpy as np

    from fr3_sim.scene import HOME_Q, GRIPPER_OPEN

    keys = [(0.0, HOME_Q, GRIPPER_OPEN)]
    cursor = 0.0
    for duration, q, gripper in segments:
        cursor += duration
        keys.append((cursor, np.asarray(q, dtype=float), float(gripper)))

    total = keys[-1][0]
    steps = max(1, int(round(total / dt)))
    timeline = []
    segment_index = 1
    for i in range(steps):
        t = min(total, i * dt)
        while segment_index < len(keys) - 1 and t > keys[segment_index][0]:
            segment_index += 1
        t0, q0, g0 = keys[segment_index - 1]
        t1, q1, g1 = keys[segment_index]
        alpha = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        smooth = 0.5 - 0.5 * np.cos(np.pi * np.clip(alpha, 0.0, 1.0))
        timeline.append((q0 + (q1 - q0) * smooth, g0 + (g1 - g0) * smooth))
    return timeline


def _play_viewer(model, data, timeline, dt: float) -> None:
    import time

    import mujoco.viewer

    from fr3_sim.scene import set_ctrl

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for q, gripper in timeline:
            if not viewer.is_running():
                break
            set_ctrl(model, data, q, gripper)
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(dt)


if __name__ == "__main__":
    main()
