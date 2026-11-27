#!/usr/bin/env python3
"""学習した方策の関節指令で、MuJoCo の左腕を動かす。

成功条件の採点はしません。腕がホームから動いたことだけを確認します。
出した指令は Genesis が同じ関節を再生できるように残します。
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

from fr3_sim.vla_data import ACTION_NAMES, FPS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ROOT / "outputs" / "vla_dataset")
    parser.add_argument("--source", type=Path, default=ROOT / "outputs" / "dataset")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    output = args.output or (ROOT / "outputs" / f"{args.policy.name}_rollout")
    output.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    import mujoco
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from PIL import Image

    from fr3_sim.duo import ACTIVE_ARM, RECORD_CAMERAS, arm_joints, build_model, reset_episode, set_arm_ctrl
    from fr3_sim.ik import arm_qpos, joint_limits
    from fr3_sim.scene import GRIPPER_OPEN, HOME_Q, IMAGE_HEIGHT, IMAGE_WIDTH
    from fr3_sim.vla_data import ACTION_NAMES, FPS, POLICY_HEIGHT, POLICY_WIDTH, REPO_ID
    from fr3_sim.task import MODEL_CAMERAS

    meta_path = args.source / f"{args.episode:03d}" / "meta.json"
    episode_meta = json.loads(meta_path.read_text())
    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = "cuda"
    cfg.pretrained_path = args.policy
    meta = LeRobotDatasetMetadata(REPO_ID, root=args.dataset)
    policy = make_policy(cfg, ds_meta=meta, pretrained_path=args.policy)
    preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=args.policy)
    policy.reset()
    policy.eval()

    model = build_model()
    data = mujoco.MjData(model)
    joints = arm_joints(ACTIVE_ARM)
    limits = joint_limits(model, joints)
    reset_episode(model, data, (float(episode_meta["start_xy"][0]), float(episode_meta["start_xy"][1])))
    for _ in range(400):
        set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
        set_arm_ctrl(model, data, ACTIVE_ARM, HOME_Q, GRIPPER_OPEN)
        mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    dt = float(model.opt.timestep)
    frame_interval = max(1, int(round((1.0 / FPS) / dt)))
    videos = {name: [] for name in RECORD_CAMERAS}
    commands = []
    peak = 0.0
    right_peak = 0.0
    command = np.concatenate([HOME_Q, [GRIPPER_OPEN]]).astype(np.float32)
    for frame in range(args.frames):
        observation = _observation(torch, mujoco, renderer, model, data, command, episode_meta["sentence"])
        batch = preprocessor(observation)
        action = postprocessor(policy.select_action(batch))
        command = _clip(_to_numpy(action), limits)
        for _ in range(frame_interval):
            set_arm_ctrl(model, data, ACTIVE_ARM, command[:7], float(command[7]))
            set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
            mujoco.mj_step(model, data)
        if not np.isfinite(command).all() or not np.isfinite(data.qpos).all():
            raise SystemExit("関節指令が有限ではありません。")
        peak = max(peak, float(np.linalg.norm(arm_qpos(model, data, joints) - HOME_Q)))
        right_peak = max(right_peak, float(np.linalg.norm(arm_qpos(model, data, arm_joints("right")) - HOME_Q)))
        commands.append(command.copy())
        for name in RECORD_CAMERAS:
            renderer.update_scene(data, camera=name)
            videos[name].append(renderer.render().copy())

    _write_commands(output / "commands.csv", commands, dt * frame_interval)
    _write_videos(output, videos, Image)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    print(f"左腕の最大関節移動量: {peak:.3f} rad")
    print(f"右腕の最大関節移動量: {right_peak:.3f} rad")
    print(f"終了時の箱の位置: {np.array2string(data.xpos[cube_id], precision=3)}")
    print(f"映像: {output}")
    if peak < 0.15 or right_peak > 0.35:
        raise SystemExit("左腕が動いていないか、右腕がホームから離れました。")


def _observation(torch, mujoco, renderer, model, data, command, sentence: str) -> dict:
    from fr3_sim.task import MODEL_CAMERAS
    from fr3_sim.vla_data import POLICY_HEIGHT, POLICY_WIDTH

    sample = {
        "observation.state": torch.as_tensor(command, dtype=torch.float32),
        "task": sentence,
    }
    for camera in MODEL_CAMERAS:
        renderer.update_scene(data, camera=camera)
        image = renderer.render()
        image = _resize(image, POLICY_WIDTH, POLICY_HEIGHT)
        sample[f"observation.images.{camera}"] = torch.as_tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
    return sample


def _resize(image, width: int, height: int):
    import numpy as np
    from PIL import Image

    resized = Image.fromarray(image).resize((width, height), Image.BILINEAR)
    return np.array(resized, dtype=np.uint8, copy=True)


def _to_numpy(action):
    import numpy as np
    import torch

    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape[0] != 8:
        raise SystemExit(f"関節指令の長さが 8 ではありません: {action.shape[0]}")
    return action


def _clip(command, limits):
    import numpy as np

    command = command.copy()
    command[:7] = np.clip(command[:7], limits[:, 0], limits[:, 1])
    command[7] = float(np.clip(command[7], 0.0, 255.0))
    return command


def _write_commands(path: Path, commands, dt: float) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t", *ACTION_NAMES])
        for index, command in enumerate(commands):
            writer.writerow([round(index * dt, 4), *[round(float(value), 6) for value in command]])


def _write_videos(output: Path, videos: dict, image_cls) -> None:
    import cv2
    import numpy as np

    for name, frames in videos.items():
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(
            str(output / f"{name}.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (width, height),
        )
        if not writer.isOpened():
            raise SystemExit(f"映像を開けません: {name}")
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
    mid = {name: frames[len(frames) // 2] for name, frames in videos.items()}
    strip = np.concatenate([mid[name] for name in videos], axis=1)
    image_cls.fromarray(strip).save(output / "preview.png")


if __name__ == "__main__":
    main()
