#!/usr/bin/env python3
"""学習した方策の関節指令で、MuJoCo の左腕を動かす。

評価用は、持ち上げ 5 cm 以上、置き位置の水平誤差 6 cm 以下、台へ戻ること。
単体の実行は、その1本の映像と関節指令を残します。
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
    parser.add_argument("--split", choices=("val", "train"), default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--no-video", action="store_true")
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

    from fr3_sim.duo import build_model
    from fr3_sim.scene import IMAGE_HEIGHT, IMAGE_WIDTH
    from fr3_sim.vla_data import REPO_ID

    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = "cuda"
    cfg.pretrained_path = args.policy
    meta = LeRobotDatasetMetadata(REPO_ID, root=args.dataset)
    policy = make_policy(cfg, ds_meta=meta, pretrained_path=args.policy)
    preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=args.policy)
    # 予測した区間の途中で観測し直すと、指が箱から外れる。区間は最後まで使う。
    policy.config.n_action_steps = policy.config.chunk_size
    policy.eval()

    model = build_model()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    episodes = _episodes(args)
    results = []
    for index, episode in enumerate(episodes):
        # SmolVLA は区間ごとに乱数から指令を作る。各エピソードの先頭で同じ種に戻す。
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        policy.reset()
        record = (not args.no_video) and index == 0
        result = _run_episode(
            np,
            torch,
            mujoco,
            model,
            data,
            renderer,
            policy,
            preprocessor,
            postprocessor,
            episode,
            args.frames,
            record,
            output,
            Image,
        )
        results.append(result)
        mark = "成功" if result["ok"] else "失敗"
        print(
            f"{result['episode']} {mark}  持ち上げ {result['lift_height']} m  "
            f"誤差 {result['place_error']} m  終了 {result['final_xy']}  閉じた指と箱 {result['closed_gap']} m",
            flush=True,
        )
    succeeded = sum(item["ok"] for item in results)
    print(f"成功 {succeeded} / {len(results)}")
    (output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    if results[0]["peak"] < 0.15:
        raise SystemExit("左腕が動いていません。")


def _episodes(args) -> list[tuple[int, dict]]:
    if args.split is None:
        path = args.source / f"{args.episode:03d}" / "meta.json"
        return [(args.episode, json.loads(path.read_text()))]
    found = []
    for path in sorted(args.source.glob("*/meta.json")):
        meta = json.loads(path.read_text())
        if meta.get("split") == args.split:
            found.append((int(path.parent.name), meta))
    expected = {"val": 9, "train": 18}[args.split]
    if len(found) != expected:
        raise SystemExit(f"{args.split} は {expected} 本である必要があります。見つかったのは {len(found)} 本です。")
    return found


def _run_episode(
    np,
    torch,
    mujoco,
    model,
    data,
    renderer,
    policy,
    preprocessor,
    postprocessor,
    episode,
    frames: int,
    record: bool,
    output: Path,
    image_cls,
) -> dict:
    from fr3_sim.duo import ACTIVE_ARM, RECORD_CAMERAS, arm_joints, pinch_site, reset_episode, set_arm_ctrl
    from fr3_sim.ik import arm_qpos, joint_limits
    from fr3_sim.scene import CUBE_HALF, GRIPPER_OPEN, HOME_Q
    from fr3_sim.task import LIFT_MIN, PLACE_MAX_ERROR

    index, meta = episode
    joints = arm_joints(ACTIVE_ARM)
    right = arm_joints("right")
    limits = joint_limits(model, joints)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    pinch_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, pinch_site(ACTIVE_ARM))
    reset_episode(model, data, (float(meta["start_xy"][0]), float(meta["start_xy"][1])))
    for _ in range(400):
        set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
        set_arm_ctrl(model, data, ACTIVE_ARM, HOME_Q, GRIPPER_OPEN)
        mujoco.mj_step(model, data)
    rest = data.xpos[cube_id].copy()
    goal = np.asarray(meta["place_xy"], dtype=float)

    dt = float(model.opt.timestep)
    frame_interval = max(1, int(round((1.0 / FPS) / dt)))
    videos = {name: [] for name in RECORD_CAMERAS} if record else None
    commands = []
    peak = 0.0
    right_peak = 0.0
    highest = float(rest[2])
    closed_gap = float("inf")
    command = np.concatenate([HOME_Q, [GRIPPER_OPEN]]).astype(np.float32)
    for _frame in range(frames):
        observation = _observation(torch, renderer, data, command, meta["sentence"])
        action = postprocessor(policy.select_action(preprocessor(observation)))
        command = _clip(np, _to_numpy(np, torch, action), limits)
        for _ in range(frame_interval):
            set_arm_ctrl(model, data, ACTIVE_ARM, command[:7], float(command[7]))
            set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
            mujoco.mj_step(model, data)
        if not np.isfinite(command).all() or not np.isfinite(data.qpos).all():
            raise SystemExit("関節指令が有限ではありません。")
        peak = max(peak, float(np.linalg.norm(arm_qpos(model, data, joints) - HOME_Q)))
        right_peak = max(right_peak, float(np.linalg.norm(arm_qpos(model, data, right) - HOME_Q)))
        highest = max(highest, float(data.xpos[cube_id][2]))
        if command[7] > 110:
            gap = float(np.linalg.norm(data.site_xpos[pinch_id] - data.xpos[cube_id]))
            closed_gap = min(closed_gap, gap)
        commands.append(command.copy())
        if videos is not None:
            for name in RECORD_CAMERAS:
                renderer.update_scene(data, camera=name)
                videos[name].append(renderer.render().copy())

    final = data.xpos[cube_id].copy()
    lift_height = float(highest - rest[2])
    place_error = float(np.linalg.norm(final[:2] - goal))
    ok = (
        np.isfinite(final).all()
        and lift_height >= LIFT_MIN
        and place_error <= PLACE_MAX_ERROR
        and final[2] <= rest[2] + CUBE_HALF
        and final[2] <= 0.2
        and right_peak <= 0.35
    )
    if record:
        _write_commands(output / "commands.csv", commands, dt * frame_interval)
        _write_videos(output, videos, image_cls)
    return {
        "episode": f"{index:03d}",
        "sentence": meta["sentence"],
        "ok": bool(ok),
        "lift_height": round(lift_height, 4),
        "place_error": round(place_error, 4),
        "final_xy": [round(float(final[0]), 4), round(float(final[1]), 4)],
        "closed_gap": round(closed_gap, 4) if np.isfinite(closed_gap) else None,
        "peak": round(peak, 4),
        "right_error": round(right_peak, 4),
    }


def _observation(torch, renderer, data, command, sentence: str) -> dict:
    from fr3_sim.task import MODEL_CAMERAS
    from fr3_sim.vla_data import POLICY_HEIGHT, POLICY_WIDTH

    sample = {
        "observation.state": torch.as_tensor(command, dtype=torch.float32),
        "task": sentence,
    }
    for camera in MODEL_CAMERAS:
        renderer.update_scene(data, camera=camera)
        image = _resize(renderer.render(), POLICY_WIDTH, POLICY_HEIGHT)
        sample[f"observation.images.{camera}"] = torch.as_tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
    return sample


def _resize(image, width: int, height: int):
    import numpy as np
    from PIL import Image

    resized = Image.fromarray(image).resize((width, height), Image.BILINEAR)
    return np.array(resized, dtype=np.uint8, copy=True)


def _to_numpy(np, torch, action):
    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape[0] != 8:
        raise SystemExit(f"関節指令の長さが 8 ではありません: {action.shape[0]}")
    return action


def _clip(np, command, limits):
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
