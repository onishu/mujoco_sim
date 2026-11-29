#!/usr/bin/env python3
"""学習用のログを LeRobot の形式にする。

入れるのは頭と両手首の RGB と、左腕の関節指令だけです。
深度、画像座標の列、meta.json の置き位置は読みません。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_sim.vla_data import FPS, REPO_ID, features, load_commands, load_rgb, train_episodes  # noqa: E402
from fr3_sim.task import MODEL_CAMERAS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, nargs="+", default=[ROOT / "outputs" / "dataset"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "vla_dataset")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        if not args.force:
            raise SystemExit(f"すでにあります: {args.output}")
        shutil.rmtree(args.output)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    episodes = [episode for source in args.dataset for episode in train_episodes(source)]
    dataset = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=FPS,
        features=features(),
        root=args.output,
        robot_type="fr3_duo",
        use_videos=False,
        image_writer_threads=4,
    )
    for episode in episodes:
        sentence, commands = load_commands(episode)
        for frame, command in enumerate(commands):
            sample = {"task": sentence, "observation.state": command, "action": command}
            for camera in MODEL_CAMERAS:
                sample[f"observation.images.{camera}"] = load_rgb(episode, camera, frame)
            dataset.add_frame(sample)
        dataset.save_episode()
        print(f"変換: {episode.parent.name}/{episode.name} {len(commands)} フレーム", flush=True)
    dataset.finalize()
    print(f"保存: {args.output}", flush=True)


if __name__ == "__main__":
    main()
