#!/usr/bin/env python3
"""DAgger の交代収集。方策を途中まで動かし、そこから専門家が引き直して最後まで終わらせる。

残すのは交代したあとの区間だけです。形式は collect_task.py と同じ（RGB と関節指令）。
VLA の追加学習用なので、深度と画像座標は残しません。配置は学習用の範囲から新しく引き、
評価用の開始位置の 2 cm 以内は使いません。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="方策の学習に使った LeRobot データ")
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--takeover-min", type=int, default=30)
    parser.add_argument("--takeover-max", type=int, default=170)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")

    import numpy as np
    import torch
    import mujoco
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from PIL import Image

    from fr3_sim.duo import ACTIVE_ARM, SENSOR_CAMERAS, arm_joints, build_model, reset_boxes, set_arm_ctrl
    from fr3_sim.expert import holding_target, play, positions, recovery_waypoints, settle, solve
    from fr3_sim.ik import joint_limits
    from fr3_sim.scene import GRIPPER_OPEN, HOME_Q, IMAGE_HEIGHT, IMAGE_WIDTH
    from fr3_sim.task import MODEL_CAMERAS
    from fr3_sim.tasks import case_to_meta, expert_points, get_task, score
    from fr3_sim.vla_data import FPS, REPO_ID
    from rollout_vla import _clip, _observation, _to_numpy

    task = get_task(args.task)
    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = "cuda"
    cfg.pretrained_path = args.policy
    meta = LeRobotDatasetMetadata(REPO_ID, root=args.dataset)
    policy = make_policy(cfg, ds_meta=meta, pretrained_path=args.policy)
    preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=args.policy)
    policy.config.n_action_steps = policy.config.chunk_size
    policy.eval()

    model = build_model(task.boxes)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    names = [name for name, _ in task.boxes]
    joints = arm_joints(ACTIVE_ARM)
    limits = joint_limits(model, joints)
    dt = float(model.opt.timestep)
    frame_interval = max(1, int(round((1.0 / FPS) / dt)))
    rng = np.random.default_rng(args.seed + 1)
    cases = task.train_cases(args.episodes, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    kept = 0
    for index, case in enumerate(cases):
        episode = args.output / f"{index:03d}"
        if (episode / "meta.json").is_file():
            kept += 1
            continue
        torch.manual_seed(index)
        policy.reset()
        reset_boxes(model, data, case.starts)
        settle(model, data)
        rest = positions(model, data, names)
        takeover = int(rng.integers(args.takeover_min, args.takeover_max + 1))
        command = np.concatenate([HOME_Q, [GRIPPER_OPEN]]).astype(np.float32)
        for _ in range(takeover):
            observation = _observation(torch, renderer, data, command, case.sentence)
            action = postprocessor(policy.select_action(preprocessor(observation)))
            command = _clip(np, _to_numpy(np, torch, action), limits)
            for _ in range(frame_interval):
                set_arm_ctrl(model, data, ACTIVE_ARM, command[:7], float(command[7]))
                set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
                mujoco.mj_step(model, data)

        now = positions(model, data, names)
        holding = holding_target(model, data, case.target, float(rest[case.target][2]))
        goal_rest = dict(now)
        goal_rest[case.target] = rest[case.target]
        _, place, _ = expert_points(case, goal_rest)
        grasp_now = now[case.target].copy()
        try:
            plan = solve(model, data, recovery_waypoints(model, data, grasp_now, place, holding))
        except SystemExit as exc:
            print(f"{index:03d} 引き直せません: {exc}", flush=True)
            continue

        for camera in SENSOR_CAMERAS:
            (episode / "images" / camera).mkdir(parents=True, exist_ok=True)
        rows = []

        def record(step_index, q_cmd, gripper):
            if step_index % frame_interval != 0:
                return
            frame = len(rows)
            row = {"t": round(step_index * dt, 4), "gripper": gripper}
            for joint_index, value in enumerate(q_cmd):
                row[f"q{joint_index + 1}"] = round(float(value), 6)
            rows.append(row)
            for camera in SENSOR_CAMERAS:
                renderer.update_scene(data, camera=camera)
                Image.fromarray(renderer.render()).save(
                    episode / "images" / camera / f"{frame:04d}.jpg", quality=80
                )

        played = play(model, data, plan, case.target, on_step=record)
        final = positions(model, data, names)
        lift = played["max_z"] - float(rest[case.target][2])
        result = score(case, rest, final, lift, played["right_peak"])
        mark = "成功" if result["ok"] else "失敗"
        print(
            f"{index:03d} {mark} 交代 {takeover} フレーム  {'持ったまま' if holding else '掴み直し'}  "
            f"誤差 {result['place_error']} m  {case.sentence}",
            flush=True,
        )
        if not result["ok"]:
            shutil.rmtree(episode)
            continue
        meta_out = case_to_meta(task, case)
        meta_out.update(
            {
                "fps": FPS,
                "model_cameras": list(MODEL_CAMERAS),
                "recorded_cameras": list(SENSOR_CAMERAS),
                "dagger": True,
                "takeover_frame": takeover,
                "holding_at_takeover": bool(holding),
                "frames": len(rows),
            }
        )
        with (episode / "actions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        # meta.json は最後に書く。PC が止まっても、書きかけの回は meta.json がなく、次の実行で取り直す。
        os.sync()
        (episode / "meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n")
        os.sync()
        kept += 1
    renderer.close()
    print(f"残した交代収集: {kept} / {len(cases)}")
    print(f"ログ: {args.output}")


if __name__ == "__main__":
    main()
