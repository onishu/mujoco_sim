#!/usr/bin/env python3
"""円柱のペグを掴み、漏斗付きの穴の上で離して差し込む。

指は穴に入れない。ペグの先だけを穴の上まで運び、開いて落とす。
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
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "peg_in_hole")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--viewer", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import numpy as np
    import mujoco

    from fr3_sim.ik import arm_dof_indices, arm_qpos, joint_limits, pinch_command
    from fr3_sim.scene import (
        CAMERA_NAMES,
        GRIPPER_OPEN,
        HOLE_XY,
        HOME_Q,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        PINCH_SITE,
        apply_arm_qpos,
        build_model,
        set_ctrl,
    )

    model = build_model(assembly=True)
    data = mujoco.MjData(model)
    apply_arm_qpos(model, data, HOME_Q)
    set_ctrl(model, data, HOME_Q, GRIPPER_OPEN)
    mujoco.mj_forward(model, data)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PINCH_SITE)
    peg_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "peg")
    dofs = arm_dof_indices(model)
    limits = joint_limits(model)
    dt = float(model.opt.timestep)
    # 直径 4 cm。立方体を挟んだときと同じ閉じ量。
    grip = 220.0

    for _ in range(400):
        mujoco.mj_step(model, data)
    rest = data.xpos[peg_id].copy()
    grasp = rest.copy()
    above = grasp + np.array([0.0, 0.0, 0.12])
    # 先が漏斗のすぐ上に来る高さで離す。
    release = np.array([HOLE_XY[0], HOLE_XY[1], rest[2] + 0.09])

    waypoints = (
        ("approach", above, GRIPPER_OPEN, 2.5),
        ("descend", grasp, GRIPPER_OPEN, 2.0),
        ("close", grasp, grip, 1.2),
        ("lift", above, grip, 1.8),
        ("carry", release, grip, 2.5),
        ("hold", release, grip, 0.8),
        ("open", release, GRIPPER_OPEN, 1.0),
        ("retreat", release + np.array([0.0, 0.0, 0.14]), GRIPPER_OPEN, 1.6),
    )

    frames: dict[str, list] = {name: [] for name in CAMERA_NAMES}
    renderer = None if args.viewer else _renderer(mujoco, model, IMAGE_HEIGHT, IMAGE_WIDTH)
    frame_interval = max(1, int(round((1.0 / args.fps) / dt)))
    step_index = 0
    lifted = rest.copy()
    plan = mujoco.MjData(model)

    def joint_goal(target: np.ndarray) -> np.ndarray:
        """接触で乱されないよう、今の姿勢から目標までの関節角を先に解く。"""
        plan.qpos[:] = data.qpos
        plan.qvel[:] = 0.0
        mujoco.mj_forward(model, plan)
        q_goal = arm_qpos(model, plan)
        for _ in range(60):
            q_goal = pinch_command(model, plan, site_id, target, dofs, limits)
            apply_arm_qpos(model, plan, q_goal)
            mujoco.mj_forward(model, plan)
        return q_goal

    def play(viewer=None) -> None:
        nonlocal step_index, lifted
        import time
        for name, target, gripper, duration in waypoints:
            q_start = arm_qpos(model, data)
            q_goal = joint_goal(target)
            nsteps = int(round(duration / dt))
            for i in range(nsteps):
                if viewer is not None and not viewer.is_running():
                    return
                alpha = min(1.0, i / (nsteps * 0.85))
                set_ctrl(model, data, q_start * (1.0 - alpha) + q_goal * alpha, gripper)
                mujoco.mj_step(model, data)
                if name == "lift" and i == nsteps - 1:
                    lifted = data.xpos[peg_id].copy()
                if viewer is not None:
                    viewer.sync()
                    time.sleep(dt)
                elif renderer is not None and step_index % frame_interval == 0:
                    for camera in CAMERA_NAMES:
                        renderer.update_scene(data, camera=camera)
                        frames[camera].append(renderer.render().copy())
                step_index += 1

    if args.viewer:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(model, data) as viewer:
            play(viewer)
        return

    play()

    if renderer is not None:
        renderer.close()
    args.output.mkdir(parents=True, exist_ok=True)
    _write_videos(frames, args.output, args.fps)

    final = data.xpos[peg_id].copy()
    upright = abs(float(data.xmat[peg_id].reshape(3, 3)[:, 2] @ np.array([0.0, 0.0, 1.0])))
    lift_height = float(lifted[2] - rest[2])
    hole_error = float(np.linalg.norm(final[:2] - np.array(HOLE_XY)))
    print(f"掴む前: {np.round(rest, 3)}")
    print(f"持ち上げ時: {np.round(lifted, 3)}  高さ増分 {lift_height:.3f} m")
    print(f"終了時: {np.round(final, 3)}  穴からの水平誤差 {hole_error:.3f} m  直立 {upright:.2f}")
    print(f"映像: {args.output}")

    seated = hole_error < 0.012 and 0.03 < final[2] < 0.05 and upright > 0.95
    exploded = not np.isfinite(data.qpos).all() or not np.isfinite(final).all()
    if exploded or lift_height < 0.08 or not seated:
        raise SystemExit("ペグを穴に差し込めませんでした。")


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
