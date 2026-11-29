#!/usr/bin/env python3
"""言語つきのタスクを台本の専門家で実行し、VLM と VLA が同じログを読める形で残す。

画像は 20 fps。関節は再生している指令。把持点と置き点は、各カメラの正規化座標。
置き点は置く面（台か、下になる箱の上面）の中心です。
センサ3台は RGB に加え、同じ画素の深度をミリメートルの 16bit PNG で残す。0 は無効。
物体の位置そのものは学習用の列に入れない。評価用は meta.json の split で分かる。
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="pick_place")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--train", type=int, default=300, help="ランダムな配置の学習用の本数")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="0 なら全部")
    parser.add_argument("--fps", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")

    import imageio.v2 as imageio
    import mujoco

    from fr3_sim.duo import build_model
    from fr3_sim.scene import IMAGE_HEIGHT, IMAGE_WIDTH
    from fr3_sim.tasks import get_task

    task = get_task(args.task)
    output = args.output or (ROOT / "outputs" / f"dataset_{task.name}")
    cases = task.val_cases() + task.train_cases(args.train, args.seed)
    if args.limit:
        cases = cases[: args.limit]

    model = build_model(task.boxes)
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    frame_interval = max(1, int(round((1.0 / args.fps) / dt)))
    renderer = mujoco.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)

    output.mkdir(parents=True, exist_ok=True)
    failed = []
    for index, case in enumerate(cases):
        episode = output / f"{index:03d}"
        if (episode / "meta.json").is_file():
            continue
        result = _run_episode(mujoco, model, data, renderer, imageio, episode, task, case, dt, frame_interval, args.fps)
        mark = "成功" if result["ok"] else "失敗"
        print(
            f"{index:03d} {case.split} {mark} {case.sentence}  持ち上げ {result['lift_height']} m  "
            f"誤差 {result['place_error']} m",
            flush=True,
        )
        if not result["ok"]:
            shutil.rmtree(episode)
            if case.split == "val":
                raise SystemExit(f"評価用 {index:03d} を専門家が失敗しました: {result}")
            failed.append(index)

    renderer.close()
    print(f"エピソード数: {len(cases) - len(failed)}  専門家の失敗で除いた学習用: {len(failed)}")
    print(f"ログ: {output}")


def _run_episode(mujoco, model, data, renderer, imageio, episode, task, case, dt, frame_interval, fps) -> dict:
    import numpy as np

    from fr3_sim.depth import render_color_and_depth
    from fr3_sim.duo import SENSOR_CAMERAS, reset_boxes
    from fr3_sim.expert import play, positions, settle, solve, waypoints
    from fr3_sim.project import image_point
    from fr3_sim.task import MODEL_CAMERAS
    from fr3_sim.tasks import case_to_meta, expert_points, score

    names = [name for name, _ in task.boxes]
    reset_boxes(model, data, case.starts)
    settle(model, data)
    rest = positions(model, data, names)
    grasp, place, label = expert_points(case, rest)
    plan = solve(model, data, waypoints(grasp, place))

    for camera in SENSOR_CAMERAS:
        (episode / "images" / camera).mkdir(parents=True, exist_ok=True)
        (episode / "depth" / camera).mkdir(parents=True, exist_ok=True)
    rows = []
    frame_index = [0]

    def record(step_index, q_cmd, gripper):
        if step_index % frame_interval != 0:
            return
        row = {"t": round(step_index * dt, 4), "gripper": gripper}
        for joint_index, value in enumerate(q_cmd):
            row[f"q{joint_index + 1}"] = round(float(value), 6)
        for camera in MODEL_CAMERAS:
            for name, point in (("grasp", grasp), ("place", label)):
                pix = image_point(model, data, camera, point)
                row[f"{camera}_{name}_u"] = "" if pix is None else round(pix[0], 5)
                row[f"{camera}_{name}_v"] = "" if pix is None else round(pix[1], 5)
        rows.append(row)
        for camera in SENSOR_CAMERAS:
            color, depth = render_color_and_depth(renderer, data, camera)
            imageio.imwrite(episode / "images" / camera / f"{frame_index[0]:04d}.jpg", color, quality=80)
            millimeters = np.clip(np.round(depth * 1000.0), 0, 65535).astype(np.uint16)
            imageio.imwrite(episode / "depth" / camera / f"{frame_index[0]:04d}.png", millimeters)
        frame_index[0] += 1

    played = play(model, data, plan, case.target, on_step=record)
    final = positions(model, data, names)
    result = score(case, rest, final, played["lift_height"], played["right_peak"])

    meta = case_to_meta(task, case)
    meta.update(
        {
            "fps": fps,
            "model_cameras": list(MODEL_CAMERAS),
            "recorded_cameras": list(SENSOR_CAMERAS),
            "depth_cameras": list(SENSOR_CAMERAS),
            "depth_unit": "millimeter",
            "depth_invalid": 0,
            "lift_height": result["lift_height"],
            "place_error": result["place_error"],
            "frames": frame_index[0],
        }
    )
    with (episode / "actions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    # meta.json は最後に書く。PC が止まっても、書きかけの回は meta.json がなく、次の実行で取り直す。
    os.sync()
    (episode / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    os.sync()
    return result


if __name__ == "__main__":
    main()
