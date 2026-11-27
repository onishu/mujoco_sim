#!/usr/bin/env python3
"""左腕で赤い立方体を掴み、文が指定する位置へ置く。右腕はホームのまま。

置き位置の印は出さない。文と座標の対応は fr3_sim.task にある。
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
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "duo_pick_place")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--sentence", default=None, help="fr3_sim.task.SENTENCES のどれか")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import numpy as np
    import mujoco

    from fr3_sim.duo import (
        ACTIVE_ARM,
        RECORD_CAMERAS,
        arm_joints,
        build_model,
        park_home,
        pinch_site,
        set_arm_ctrl,
    )
    from fr3_sim.ik import arm_dof_indices, joint_limits
    from fr3_sim.scene import CUBE_HALF, GRIPPER_OPEN, HOME_Q, IMAGE_HEIGHT, IMAGE_WIDTH
    from fr3_sim.task import CANONICAL_SENTENCE, LIFT_MIN, PLACE_MAX_ERROR, SENTENCES

    sentence = args.sentence or CANONICAL_SENTENCE
    if sentence not in SENTENCES:
        raise SystemExit(f"未定義の文です: {sentence}")
    place_xy = np.array(SENTENCES[sentence], dtype=float)

    model = build_model()
    data = mujoco.MjData(model)
    park_home(model, data)
    mujoco.mj_forward(model, data)

    joints = arm_joints(ACTIVE_ARM)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, pinch_site(ACTIVE_ARM))
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    dofs = arm_dof_indices(model, joints)
    limits = joint_limits(model, joints)
    dt = float(model.opt.timestep)

    for _ in range(400):
        mujoco.mj_step(model, data)
    rest = data.xpos[cube_id].copy()
    pick = rest.copy()
    place = np.array([place_xy[0], place_xy[1], rest[2]])
    above = 0.12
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

    # 傾いた肩だと、接触中の逆運動学は1歩が小さく、位置制御が持ち上げを追えない。
    # 接触の前に関節角を解いて、その目標を再生する。
    plan = _solve(mujoco, model, data, site_id, dofs, limits, joints, waypoints)
    frames: dict[str, list] = {name: [] for name in RECORD_CAMERAS}
    renderer = None
    if not args.viewer and not args.no_video:
        renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    frame_interval = max(1, int(round((1.0 / args.fps) / dt)))
    step_index = 0
    right_error = 0.0
    q_prev = _arm_qpos(mujoco, model, data, joints)

    def arm_qpos_right() -> np.ndarray:
        return _arm_qpos(mujoco, model, data, arm_joints("right"))

    if args.viewer:
        _play(mujoco, model, data, plan, q_prev, dt)
        return

    lifted = rest.copy()
    for name, q_goal, gripper, _duration in plan:
        nsteps = int(round(_duration / dt))
        for i in range(nsteps):
            alpha = 0.5 - 0.5 * np.cos(np.pi * i / max(nsteps - 1, 1))
            q_cmd = q_prev * (1.0 - alpha) + q_goal * alpha
            set_arm_ctrl(model, data, ACTIVE_ARM, q_cmd, gripper)
            set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
            right_error = max(right_error, float(np.linalg.norm(arm_qpos_right() - HOME_Q)))
            mujoco.mj_step(model, data)
            if renderer is not None and step_index % frame_interval == 0:
                for camera in RECORD_CAMERAS:
                    renderer.update_scene(data, camera=camera)
                    frames[camera].append(renderer.render().copy())
            step_index += 1
        q_prev = q_goal
        if name == "lift":
            lifted = data.xpos[cube_id].copy()

    if renderer is not None:
        renderer.close()
        args.output.mkdir(parents=True, exist_ok=True)
        _write_videos(frames, args.output, args.fps)

    final = data.xpos[cube_id].copy()
    lift_height = float(lifted[2] - rest[2])
    place_error = float(np.linalg.norm(final[:2] - place_xy))
    print(f"文: {sentence}")
    print(f"置き前の立方体: {np.round(rest, 3)}")
    print(f"持ち上げ時: {np.round(lifted, 3)}  高さ増分 {lift_height:.3f} m")
    print(f"終了時: {np.round(final, 3)}  置き位置誤差 {place_error:.3f} m")
    print(f"右腕のホームからの最大ずれ: {right_error:.3f} rad")
    if not args.no_video:
        print(f"映像: {args.output}")

    exploded = not np.isfinite(data.qpos).all() or not np.isfinite(final).all()
    if exploded or lift_height < LIFT_MIN or place_error > PLACE_MAX_ERROR or final[2] > 0.2:
        raise SystemExit("立方体を掴んで置き位置へ移せませんでした。")
    if final[2] > rest[2] + CUBE_HALF:
        raise SystemExit("立方体が台に戻っていません。")
    if right_error > 0.35:
        raise SystemExit("右腕がホームから離れました。")


def _arm_qpos(mujoco, model, data, joints: tuple[str, ...]):
    import numpy as np

    q = np.zeros(len(joints))
    for index, name in enumerate(joints):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        q[index] = data.qpos[model.jnt_qposadr[joint_id]]
    return q


def _solve(mujoco, model, data, site_id, dofs, limits, joints, waypoints):
    import numpy as np

    from fr3_sim.duo import ACTIVE_ARM, apply_arm_qpos
    from fr3_sim.ik import arm_qpos, pinch_command

    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = 0
    mujoco.mj_forward(model, scratch)
    solved = []
    for name, target, gripper, duration in waypoints:
        for _ in range(80):
            q_cmd = pinch_command(
                model, scratch, site_id, target, dofs, limits, joints=joints
            )
            apply_arm_qpos(model, scratch, ACTIVE_ARM, q_cmd)
            mujoco.mj_forward(model, scratch)
        err = float(np.linalg.norm(scratch.site_xpos[site_id] - target))
        if err > 0.03:
            raise SystemExit(f"{name} の逆運動学が届きません。誤差 {err:.3f} m")
        solved.append((name, arm_qpos(model, scratch, joints).copy(), gripper, duration))
    return solved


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


def _play(mujoco, model, data, plan, q_prev, dt: float) -> None:
    import time

    import numpy as np
    import mujoco.viewer

    from fr3_sim.duo import ACTIVE_ARM, set_arm_ctrl
    from fr3_sim.scene import GRIPPER_OPEN, HOME_Q

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for _name, q_goal, gripper, duration in plan:
            nsteps = int(round(duration / dt))
            for i in range(nsteps):
                if not viewer.is_running():
                    return
                alpha = 0.5 - 0.5 * np.cos(np.pi * i / max(nsteps - 1, 1))
                q_cmd = q_prev * (1.0 - alpha) + q_goal * alpha
                set_arm_ctrl(model, data, ACTIVE_ARM, q_cmd, gripper)
                set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)
            q_prev = q_goal


if __name__ == "__main__":
    main()
