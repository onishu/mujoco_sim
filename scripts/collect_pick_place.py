#!/usr/bin/env python3
"""言語つき pick and place を実行し、VLM と VLA が同じログを読める形で残す。

画像は 20 fps。関節は再生している指令。把持点と置き点は、各カメラの正規化座標。
センサ3台は RGB に加え、同じ画素の深度をミリメートルの 16bit PNG で残す。0 は無効。
物体の位置そのものは学習用の列に入れない。評価用の開始位置は meta.json の split で分かる。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "dataset")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="0 なら契約の全組")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")

    import imageio.v2 as imageio
    import numpy as np
    import mujoco

    from fr3_sim.duo import ACTIVE_ARM, arm_joints, build_model, pinch_site
    from fr3_sim.ik import arm_dof_indices, joint_limits
    from fr3_sim.scene import IMAGE_HEIGHT, IMAGE_WIDTH
    from fr3_sim.task import MIN_SEPARATION, SENTENCES, START_XS, START_YS

    cases = []
    for x in START_XS:
        for y in START_YS:
            for sentence, place in SENTENCES.items():
                start = np.array([x, y], dtype=float)
                place = np.array(place, dtype=float)
                if float(np.linalg.norm(start - place)) < MIN_SEPARATION:
                    continue
                cases.append((start, sentence, place))
    if args.limit:
        cases = cases[: args.limit]

    model = build_model()
    data = mujoco.MjData(model)
    joints = arm_joints(ACTIVE_ARM)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, pinch_site(ACTIVE_ARM))
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    dofs = arm_dof_indices(model, joints)
    limits = joint_limits(model, joints)
    dt = float(model.opt.timestep)
    frame_interval = max(1, int(round((1.0 / args.fps) / dt)))
    renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)

    args.output.mkdir(parents=True, exist_ok=True)
    for index, (start, sentence, place_xy) in enumerate(cases):
        episode = args.output / f"{index:03d}"
        _run_episode(
            mujoco,
            model,
            data,
            renderer,
            imageio,
            episode,
            index,
            start,
            sentence,
            place_xy,
            joints,
            site_id,
            cube_id,
            dofs,
            limits,
            dt,
            frame_interval,
            args.fps,
        )
        print(f"{index:03d} {sentence} start {np.round(start, 2)} -> {episode}")

    renderer.close()
    print(f"エピソード数: {len(cases)}")
    print(f"ログ: {args.output}")


def _run_episode(
    mujoco,
    model,
    data,
    renderer,
    imageio,
    episode,
    index,
    start,
    sentence,
    place_xy,
    joints,
    site_id,
    cube_id,
    dofs,
    limits,
    dt,
    frame_interval,
    fps,
) -> None:
    import numpy as np

    from fr3_sim.depth import render_color_and_depth
    from fr3_sim.duo import ACTIVE_ARM, SENSOR_CAMERAS, reset_episode, set_arm_ctrl
    from fr3_sim.ik import arm_qpos, pinch_command
    from fr3_sim.project import image_point
    from fr3_sim.scene import CUBE_HALF, GRIPPER_OPEN, HOME_Q
    from fr3_sim.task import LIFT_MIN, MODEL_CAMERAS, PLACE_MAX_ERROR, VAL_START_X

    reset_episode(model, data, (float(start[0]), float(start[1])))
    for _ in range(400):
        set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
        set_arm_ctrl(model, data, ACTIVE_ARM, HOME_Q, GRIPPER_OPEN)
        mujoco.mj_step(model, data)
    rest = data.xpos[cube_id].copy()
    grasp = rest.copy()
    place = np.array([place_xy[0], place_xy[1], rest[2]])
    above = 0.12
    grip = 220.0
    waypoints = (
        ("approach", np.array([grasp[0], grasp[1], grasp[2] + above]), GRIPPER_OPEN, 3.0),
        ("descend", grasp, GRIPPER_OPEN, 2.0),
        ("close", grasp, grip, 1.2),
        ("lift", np.array([grasp[0], grasp[1], grasp[2] + above]), grip, 1.8),
        ("carry", np.array([place[0], place[1], place[2] + above]), grip, 3.0),
        ("lower", place + np.array([0.0, 0.0, 0.004]), grip, 2.0),
        ("open", place + np.array([0.0, 0.0, 0.004]), GRIPPER_OPEN, 0.8),
        ("retreat", np.array([place[0], place[1], place[2] + above]), GRIPPER_OPEN, 1.2),
    )
    plan = _solve(mujoco, model, data, site_id, dofs, limits, joints, waypoints)

    for camera in SENSOR_CAMERAS:
        (episode / "images" / camera).mkdir(parents=True, exist_ok=True)
        (episode / "depth" / camera).mkdir(parents=True, exist_ok=True)
    rows = []
    q_prev = arm_qpos(model, data, joints)
    step_index = 0
    frame_index = 0
    lifted = rest.copy()
    for name, q_goal, gripper, duration in plan:
        nsteps = int(round(duration / dt))
        for i in range(nsteps):
            alpha = 0.5 - 0.5 * np.cos(np.pi * i / max(nsteps - 1, 1))
            q_cmd = q_prev * (1.0 - alpha) + q_goal * alpha
            set_arm_ctrl(model, data, ACTIVE_ARM, q_cmd, gripper)
            set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
            mujoco.mj_step(model, data)
            if step_index % frame_interval == 0:
                row = {
                    "t": round(step_index * dt, 4),
                    "gripper": gripper,
                }
                for joint_index, value in enumerate(q_cmd):
                    row[f"q{joint_index + 1}"] = round(float(value), 6)
                for camera in MODEL_CAMERAS:
                    for label, point in (("grasp", grasp), ("place", place)):
                        pix = image_point(model, data, camera, point)
                        row[f"{camera}_{label}_u"] = "" if pix is None else round(pix[0], 5)
                        row[f"{camera}_{label}_v"] = "" if pix is None else round(pix[1], 5)
                rows.append(row)
                for camera in SENSOR_CAMERAS:
                    color, depth = render_color_and_depth(renderer, data, camera)
                    imageio.imwrite(
                        episode / "images" / camera / f"{frame_index:04d}.jpg", color, quality=80
                    )
                    millimeters = np.clip(np.round(depth * 1000.0), 0, 65535).astype(np.uint16)
                    imageio.imwrite(episode / "depth" / camera / f"{frame_index:04d}.png", millimeters)
                frame_index += 1
            step_index += 1
        q_prev = q_goal
        if name == "lift":
            lifted = data.xpos[cube_id].copy()

    final = data.xpos[cube_id].copy()
    lift_height = float(lifted[2] - rest[2])
    place_error = float(np.linalg.norm(final[:2] - place_xy))
    ok = (
        np.isfinite(final).all()
        and lift_height >= LIFT_MIN
        and place_error <= PLACE_MAX_ERROR
        and final[2] <= rest[2] + CUBE_HALF
        and final[2] <= 0.2
    )
    if not ok:
        raise SystemExit(
            f"エピソード {index} が失敗しました。持ち上げ {lift_height:.3f} m、誤差 {place_error:.3f} m"
        )

    meta = {
        "sentence": sentence,
        "start_xy": [float(start[0]), float(start[1])],
        "place_xy": [float(place_xy[0]), float(place_xy[1])],
        "split": "val" if abs(float(start[0]) - VAL_START_X) < 1e-6 else "train",
        "fps": fps,
        "model_cameras": list(MODEL_CAMERAS),
        "recorded_cameras": list(SENSOR_CAMERAS),
        "depth_cameras": list(SENSOR_CAMERAS),
        "depth_unit": "millimeter",
        "depth_invalid": 0,
        "lift_height": round(lift_height, 4),
        "place_error": round(place_error, 4),
        "frames": frame_index,
    }
    (episode / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    fieldnames = list(rows[0].keys())
    with (episode / "actions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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
            q_cmd = pinch_command(model, scratch, site_id, target, dofs, limits, joints=joints)
            apply_arm_qpos(model, scratch, ACTIVE_ARM, q_cmd)
            mujoco.mj_forward(model, scratch)
        err = float(np.linalg.norm(scratch.site_xpos[site_id] - target))
        if err > 0.03:
            raise SystemExit(f"{name} の逆運動学が届きません。誤差 {err:.3f} m")
        solved.append((name, arm_qpos(model, scratch, joints).copy(), gripper, duration))
    return solved


if __name__ == "__main__":
    main()
