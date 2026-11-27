"""VLA 用のログ変換。深度、画像座標、物体の位置は読まない。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from fr3_sim.task import MODEL_CAMERAS

REPO_ID = "local/fr3_pick_place"
FPS = 20
# 12GB の GPU で 3 台を同時に通すため、ログの 640×480 から縮める。
POLICY_HEIGHT = 240
POLICY_WIDTH = 320
ACTION_NAMES = ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "gripper"]
IMAGE_KEYS = tuple(f"observation.images.{name}" for name in MODEL_CAMERAS)


def features() -> dict:
    image = {
        "dtype": "image",
        "shape": (POLICY_HEIGHT, POLICY_WIDTH, 3),
        "names": ["height", "width", "channel"],
    }
    vector = {
        "dtype": "float32",
        "shape": (len(ACTION_NAMES),),
        "names": list(ACTION_NAMES),
    }
    spec = {key: dict(image) for key in IMAGE_KEYS}
    spec["observation.state"] = dict(vector)
    spec["action"] = dict(vector)
    return spec


def train_episodes(dataset: Path) -> list[Path]:
    episodes = []
    for episode in sorted(path for path in dataset.iterdir() if path.is_dir()):
        meta = json.loads((episode / "meta.json").read_text())
        if meta["split"] == "train":
            episodes.append(episode)
    if len(episodes) != 18:
        raise SystemExit(f"学習用は 18 本である必要があります。見つかったのは {len(episodes)} 本です。")
    return episodes


def load_commands(episode: Path) -> tuple[str, np.ndarray]:
    meta = json.loads((episode / "meta.json").read_text())
    rows = []
    with (episode / "actions.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            values = [float(row[name]) for name in ACTION_NAMES[:7]]
            values.append(float(row["gripper"]))
            rows.append(values)
    if not rows:
        raise SystemExit(f"関節指令がありません: {episode}")
    return meta["sentence"], np.asarray(rows, dtype=np.float32)


def load_rgb(episode: Path, camera: str, frame: int) -> np.ndarray:
    path = episode / "images" / camera / f"{frame:04d}.jpg"
    image = Image.open(path).convert("RGB")
    image = image.resize((POLICY_WIDTH, POLICY_HEIGHT), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)
