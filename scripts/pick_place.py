#!/usr/bin/env python3
"""赤い立方体を掴み、青い置き位置へ移す。

言語指示は使わない。指先の位置と姿勢を逆運動学で追従させ、指を閉じて持ち上げる。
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
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "pick_place")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--viewer", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import numpy as np
    import mujoco

    from fr3_sim.ik import arm_dof_indices, joint_limits, pinch_command
    from fr3_sim.scene import (
        CAMERA_NAMES,
        CUBE_HALF,
        GRIPPER_OPEN,
        HOME_Q,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        PICK_XY,
        PINCH_SITE,
        PLACE_XY,
        apply_arm_qpos,
        build_model,
        set_ctrl,
    )

    model = build_model(pick_place=True)
    data = mujoco.MjData(model)
    apply_arm_qpos(model, data, HOME_Q)
    set_ctrl(model, data, HOME_Q, GRIPPER_OPEN)
    mujoco.mj_forward(model, data)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PINCH_SITE)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    dofs = arm_dof_indices(model)
    limits = joint_limits(model)
    dt = float(model.opt.timestep)

    # 指を開ききった状態で立方体を台に落とす。
    for _ in range(400):
        mujoco.mj_step(model, data)
    rest = data.xpos[cube_id].copy()
    pick = np.array([rest[0], rest[1], rest[2]])
    place = np.array([PLACE_XY[0], PLACE_XY[1], rest[2]])
    above = 0.12
    # 4 cm の立方体を挟む。0 が全開、255 が閉じ。間隔が立方体より狭くなる所で止める。
    grip = 220.0
    grasp = pick.copy()
    release = place + np.array([0.0, 0.0, 0.004])

    waypoints = (
        ("approach", np.array([pick[0], pick[1], pick[2] + above]), GRIPPER_OPEN, 3.0),
        ("descend", grasp, GRIPPER_OPEN, 2.0),
        ("close", grasp, grip, 1.2),
        ("lift", np.array([pick[0], pick[1], pick[2] + above]), grip, 1.8),
        ("carry", np.array([place[0], place[1], place[2] + above]), grip, 3.0),
        ("lower", release, grip, 2.0),
        ("open", release, GRIPPER_OPEN, 0.8),
        ("retreat", np.array([place[0], place[1], place[2] + above]), GRIPPER_OPEN, 1.2),
    )

    frames: dict[str, list] = {name: [] for name in CAMERA_NAMES}
    renderer = None if args.viewer else _renderer(mujoco, model, IMAGE_HEIGHT, IMAGE_WIDTH)
    frame_interval = max(1, int(round((1.0 / args.fps) / dt)))
    step_index = 0

    def control_once(target: np.ndarray, gripper: float) -> float:
        q_cmd = pinch_command(model, data, site_id, target, dofs, limits)
        set_ctrl(model, data, q_cmd, gripper)
        return float(np.linalg.norm(data.site_xpos[site_id] - target))

    if args.viewer:
        _play(mujoco, model, data, waypoints, control_once, dt)
        return

    lifted = rest.copy()
    for name, target, gripper, duration in waypoints:
        nsteps = int(round(duration / dt))
        for i in range(nsteps):
            if i % 5 == 0:
                control_once(target, gripper)
            mujoco.mj_step(model, data)
            if step_index % frame_interval == 0 and renderer is not None:
                for camera in CAMERA_NAMES:
                    renderer.update_scene(data, camera=camera)
                    frames[camera].append(renderer.render().copy())
            step_index += 1
        if name == "lift":
            lifted = data.xpos[cube_id].copy()

    if renderer is not None:
        renderer.close()
    args.output.mkdir(parents=True, exist_ok=True)
    _write_videos(frames, args.output, args.fps)
    final = data.xpos[cube_id].copy()
    lift_height = float(lifted[2] - rest[2])
    place_error = float(np.linalg.norm(final[:2] - np.array(PLACE_XY)))
    print(f"置き前の立方体: {np.round(rest, 3)}")
    print(f"持ち上げ時: {np.round(lifted, 3)}  高さ増分 {lift_height:.3f} m")
    print(f"終了時: {np.round(final, 3)}  置き位置誤差 {place_error:.3f} m")
    print(f"映像: {args.output}")

    exploded = not np.isfinite(data.qpos).all() or not np.isfinite(final).all()
    if exploded or lift_height < 0.05 or place_error > 0.06 or final[2] > 0.2:
        raise SystemExit("立方体を掴んで置き位置へ移せませんでした。")
    # 置き位置のパッド上に残っていること。台に戻っていること。
    if final[2] > rest[2] + CUBE_HALF:
        raise SystemExit("立方体が台に戻っていません。")


def _renderer(mujoco, model, height: int, width: int):
    return mujoco.Renderer(model, height=height, width=width)


def _write_videos(frames: dict, output: Path, fps: int) -> None:
    import imageio
    import numpy as np

    for name, images in frames.items():
        writer = imageio.get_writer(output / f"{name}.mp4", fps=fps, codec="libx264", quality=7)
        try:
            for image in images:
                writer.append_data(image)
        finally:
            writer.close()
    if all(frames[name] for name in frames):
        mid = {name: frames[name][len(frames[name]) // 2] for name in frames}
        strip = np.concatenate([mid[name] for name in frames], axis=1)
        imageio.imwrite(output / "preview.png", strip)


def _play(mujoco, model, data, waypoints, control_once, dt: float) -> None:
    import time

    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for _name, target, gripper, duration in waypoints:
            nsteps = int(round(duration / dt))
            for i in range(nsteps):
                if not viewer.is_running():
                    return
                if i % 5 == 0:
                    control_once(target, gripper)
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)


if __name__ == "__main__":
    main()
