#!/usr/bin/env python3
"""ベルト上を +Y に流れる立方体を掴み、ベルトの外へ置く。

ベルトは定速。物体が掴み位置に来るまで指先で追従し、そこで挟む。
言語指示は使わない。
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
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "conveyor")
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
        BELT_SPEED,
        BELT_START_Y,
        BELT_TICK_COUNT,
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

    model = build_model(conveyor=True)
    data = mujoco.MjData(model)
    apply_arm_qpos(model, data, HOME_Q)
    set_ctrl(model, data, HOME_Q, GRIPPER_OPEN)
    mujoco.mj_forward(model, data)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PINCH_SITE)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    cube_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    dofs = arm_dof_indices(model)
    limits = joint_limits(model)
    dt = float(model.opt.timestep)
    grip = 220.0
    above = 0.12

    frames: dict[str, list] = {name: [] for name in CAMERA_NAMES}
    renderer = None if args.viewer else _renderer(mujoco, model, IMAGE_HEIGHT, IMAGE_WIDTH)
    frame_interval = max(1, int(round((1.0 / args.fps) / dt)))
    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(model, data)

    phase = "approach"
    phase_time = 0.0
    drive_belt = True
    lifted = None
    grasp_at = None
    step_index = 0
    max_steps = int(round(22.0 / dt))
    hover = np.array([PICK_XY[0], PICK_XY[1], CUBE_HALF + above])

    def cube_pos() -> np.ndarray:
        return data.xpos[cube_id].copy()

    def servo(target: np.ndarray, gripper: float) -> None:
        q_cmd = pinch_command(model, data, site_id, target, dofs, limits)
        set_ctrl(model, data, q_cmd, gripper)

    while step_index < max_steps and phase != "done":
        if viewer is not None and not viewer.is_running():
            break
        cube = cube_pos()
        pinch = data.site_xpos[site_id]
        horizontal = float(np.linalg.norm(pinch[:2] - cube[:2]))
        if phase == "approach":
            servo(hover, GRIPPER_OPEN)
            if phase_time > 1.0 and float(np.linalg.norm(pinch - hover)) < 0.03:
                phase = "wait"
                phase_time = 0.0
        elif phase == "wait":
            servo(hover, GRIPPER_OPEN)
            # 指が届く直前に降り始める。降りている間もベルトは流れている。
            if cube[1] > -0.02 and horizontal < 0.04:
                phase = "descend"
                phase_time = 0.0
        elif phase == "descend":
            alpha = min(1.0, phase_time / 0.9)
            height = hover[2] * (1.0 - alpha) + cube[2] * alpha
            servo(np.array([cube[0], cube[1], height]), GRIPPER_OPEN)
            if alpha >= 1.0 and horizontal < 0.03:
                phase = "close"
                phase_time = 0.0
                drive_belt = False
                grasp_at = cube_pos()
        elif phase == "close":
            servo(np.array([cube[0], cube[1], cube[2]]), grip)
            if phase_time > 1.0:
                phase = "lift"
                phase_time = 0.0
        elif phase == "lift":
            anchor = grasp_at if grasp_at is not None else cube
            servo(np.array([anchor[0], anchor[1], anchor[2] + above]), grip)
            if phase_time > 1.6:
                lifted = cube_pos()
                phase = "carry"
                phase_time = 0.0
        elif phase == "carry":
            servo(np.array([PLACE_XY[0], PLACE_XY[1], CUBE_HALF + above]), grip)
            if phase_time > 2.6 and horizontal < 0.04:
                phase = "lower"
                phase_time = 0.0
        elif phase == "lower":
            servo(np.array([PLACE_XY[0], PLACE_XY[1], 0.024]), grip)
            if phase_time > 1.6:
                phase = "open"
                phase_time = 0.0
        elif phase == "open":
            servo(np.array([PLACE_XY[0], PLACE_XY[1], 0.024]), GRIPPER_OPEN)
            if phase_time > 0.7:
                phase = "retreat"
                phase_time = 0.0
        elif phase == "retreat":
            servo(np.array([PLACE_XY[0], PLACE_XY[1], 0.024 + above]), GRIPPER_OPEN)
            if phase_time > 1.0:
                phase = "done"

        if drive_belt:
            _drive_belt(model, data, cube_joint, BELT_SPEED)
        _scroll_ticks(model, data, BELT_SPEED, dt, BELT_TICK_COUNT)
        mujoco.mj_step(model, data)
        phase_time += dt
        if viewer is not None:
            viewer.sync()
        elif renderer is not None and step_index % frame_interval == 0:
            for camera in CAMERA_NAMES:
                renderer.update_scene(data, camera=camera)
                frames[camera].append(renderer.render().copy())
        step_index += 1

    if viewer is not None:
        viewer.close()
        return
    if renderer is not None:
        renderer.close()

    final = cube_pos()
    rest_z = CUBE_HALF
    lift_height = 0.0 if lifted is None else float(lifted[2] - rest_z)
    place_error = float(np.linalg.norm(final[:2] - np.array(PLACE_XY)))
    args.output.mkdir(parents=True, exist_ok=True)
    _write_videos(frames, args.output, args.fps)
    travel = 0.0 if grasp_at is None else float(grasp_at[1] - BELT_START_Y)
    print(f"終了フェーズ: {phase}")
    print(f"掴む直前: {None if grasp_at is None else np.round(grasp_at, 3)}  流れた距離 {travel:.3f} m")
    print(f"持ち上げ時: {None if lifted is None else np.round(lifted, 3)}  高さ増分 {lift_height:.3f} m")
    print(f"終了時: {np.round(final, 3)}  置き位置誤差 {place_error:.3f} m")
    print(f"映像: {args.output}")

    exploded = not np.isfinite(data.qpos).all() or not np.isfinite(final).all()
    if (
        exploded
        or phase != "done"
        or lifted is None
        or lift_height < 0.05
        or place_error > 0.06
        or final[2] > 0.2
        or travel < 0.10
    ):
        raise SystemExit("流れてくる立方体を掴んでベルトの外へ置けませんでした。")
    if abs(final[0] - PLACE_XY[0]) > 0.08:
        raise SystemExit("立方体がベルトのレーンから外れていません。")


def _drive_belt(model, data, joint_id: int, speed: float) -> None:
    adr = int(model.jnt_dofadr[joint_id])
    vertical = data.qvel[adr + 2]
    data.qvel[adr : adr + 6] = [0.0, speed, vertical, 0.0, 0.0, 0.0]


def _scroll_ticks(model, data, speed: float, dt: float, count: int) -> None:
    span = 0.72
    for index in range(count):
        body_id = model.body(f"belt_tick_{index}").id
        mocap_id = int(model.body_mocapid[body_id])
        pos = data.mocap_pos[mocap_id]
        pos[1] += speed * dt
        if pos[1] > 0.36:
            pos[1] -= span


def _renderer(mujoco, model, height: int, width: int):
    return mujoco.Renderer(model, height=height, width=width)


def _write_videos(frames: dict, output: Path, fps: int) -> None:
    import imageio
    import numpy as np

    if not frames or not any(frames.values()):
        return
    for name, images in frames.items():
        if not images:
            continue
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


if __name__ == "__main__":
    main()
