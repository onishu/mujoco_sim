#!/usr/bin/env python3
"""評価用の画像を視覚言語モデルに見せ、読み取った点へ腕を動かす。

学習はしない。モデルは頭の画像の画素で、箱の矩形と置き点を返す。
正規化してから、立方体の中心高さの水平面に落とす。正面カメラは渡さない。
頭と両手首を渡す条件と、頭だけの条件を両方残す。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
HEAD = "head"
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "outputs" / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "vlm_pick_place")
    parser.add_argument("--limit", type=int, default=0, help="0 なら評価用を全部")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    episodes = _val_episodes(args.dataset)
    if args.limit:
        episodes = episodes[: args.limit]
    if not episodes:
        raise SystemExit(f"評価用のログがありません: {args.dataset}")

    args.output.mkdir(parents=True, exist_ok=True)
    predictions = _predict(episodes)
    (args.output / "predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2) + "\n"
    )
    _release_model()

    os.environ.setdefault("MUJOCO_GL", "egl")
    results = [_execute(item) for item in predictions]
    (args.output / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    for cameras in ("all", "head"):
        group = [item for item in results if item["cameras"] == cameras]
        succeeded = sum(1 for item in group if item["ok"])
        label = "頭と両手首" if cameras == "all" else "頭だけ"
        print(f"{label}: 成功 {succeeded} / {len(group)}")
        for item in group:
            mark = "ok" if item["ok"] else "ng"
            print(
                f"  {item['episode']} {mark} {item['sentence']} "
                f"持ち上げ {item['lift_height']} m  誤差 {item['place_error']} m"
            )
    print(f"記録: {args.output}")


def _val_episodes(dataset: Path) -> list[Path]:
    found = []
    for meta_path in sorted(dataset.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("split") == "val":
            found.append(meta_path.parent)
    return found


def _predict(episodes: list[Path]) -> list[dict]:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    predicted = []
    for episode in episodes:
        meta = json.loads((episode / "meta.json").read_text())
        images = {
            name: Image.open(episode / "images" / name / "0000.jpg").convert("RGB")
            for name in meta["model_cameras"]
        }
        for cameras in ("all", "head"):
            chosen = [images["head"]] if cameras == "head" else [images[name] for name in meta["model_cameras"]]
            grasp_raw = _ask(processor, model, chosen, _grasp_prompt(cameras))
            place_raw = _ask(processor, model, chosen, _place_prompt(cameras, meta["sentence"]))
            grasp_uv = _bbox_center(grasp_raw)
            place_uv = _point(place_raw)
            head_uv = None
            if grasp_uv is not None and place_uv is not None:
                head_uv = [grasp_uv[0], grasp_uv[1], place_uv[0], place_uv[1]]
            predicted.append(
                {
                    "episode": episode.name,
                    "cameras": cameras,
                    "sentence": meta["sentence"],
                    "start_xy": meta["start_xy"],
                    "place_xy": meta["place_xy"],
                    "grasp_raw": grasp_raw,
                    "place_raw": place_raw,
                    "head_uv": head_uv,
                }
            )
            print(f"{episode.name} {cameras} {meta['sentence']}")
            print(grasp_raw.strip())
            print(place_raw.strip())
        for image in images.values():
            image.close()
    return predicted


def _grasp_prompt(cameras: str) -> str:
    where = "This is the head camera." if cameras == "head" else (
        "Image 1 is the head camera. Image 2 is the left wrist and image 3 is the right wrist."
    )
    return (
        f"{where} Locate the red cube in the head image only. "
        'Return only JSON {"bbox_2d": [x1, y1, x2, y2]} in pixels of the head image.'
    )


def _place_prompt(cameras: str, sentence: str) -> str:
    where = "This is the head camera, 640 by 480." if cameras == "head" else (
        "Image 1 is the head camera, 640 by 480. Image 2 is the left wrist and image 3 is the right wrist."
    )
    return (
        f"{where} The instruction is 「{sentence}」. "
        "奥 means farther from the camera, toward the top of the table in the head image. "
        "左 means the left side of the head image. 右 means the right side of the head image. "
        "Point to the empty table location where the red cube should be placed. Do not point at the cube. "
        'Return only JSON {"point_2d": [x, y]} in pixels of the head image.'
    )


def _ask(processor, model, images, prompt: str) -> str:
    import torch

    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(model.device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    trimmed = output[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0]


def _load_json(text: str):
    match = re.search(r"\{.*\}", text, re.S)
    if match is None:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _inside(x: float, y: float) -> bool:
    return 0.0 <= x <= IMAGE_WIDTH and 0.0 <= y <= IMAGE_HEIGHT


def _bbox_center(text: str):
    blob = _load_json(text)
    if isinstance(blob, list):
        blob = next((item for item in blob if isinstance(item, dict) and "bbox_2d" in item), None)
    if not isinstance(blob, dict) or "bbox_2d" not in blob:
        return None
    box = blob["bbox_2d"]
    if not isinstance(box, list) or len(box) != 4:
        return None
    x1, y1, x2, y2 = (float(value) for value in box)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    if not _inside(center_x, center_y):
        return None
    return center_x / IMAGE_WIDTH, center_y / IMAGE_HEIGHT


def _point(text: str):
    blob = _load_json(text)
    if isinstance(blob, list):
        blob = next((item for item in blob if isinstance(item, dict) and "point_2d" in item), None)
    if not isinstance(blob, dict) or "point_2d" not in blob:
        return None
    point = blob["point_2d"]
    if not isinstance(point, list) or len(point) != 2:
        return None
    x, y = float(point[0]), float(point[1])
    if not _inside(x, y):
        return None
    return x / IMAGE_WIDTH, y / IMAGE_HEIGHT


def _release_model() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _execute(item: dict) -> dict:
    import numpy as np
    import mujoco

    from collect_pick_place import _solve
    from fr3_sim.duo import ACTIVE_ARM, arm_joints, build_model, pinch_site, reset_episode, set_arm_ctrl
    from fr3_sim.ik import arm_dof_indices, arm_qpos, joint_limits
    from fr3_sim.project import plane_point
    from fr3_sim.scene import CUBE_HALF, GRIPPER_OPEN, HOME_Q
    from fr3_sim.task import LIFT_MIN, PLACE_MAX_ERROR

    result = {
        "episode": item["episode"],
        "cameras": item["cameras"],
        "sentence": item["sentence"],
        "ok": False,
        "lift_height": None,
        "place_error": None,
        "reason": "",
    }
    if item["head_uv"] is None:
        result["reason"] = "座標を読めませんでした"
        return result

    model = build_model()
    data = mujoco.MjData(model)
    reset_episode(model, data, (item["start_xy"][0], item["start_xy"][1]))
    mujoco.mj_forward(model, data)
    joints = arm_joints(ACTIVE_ARM)
    right_joints = arm_joints("right")
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, pinch_site(ACTIVE_ARM))
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    dofs = arm_dof_indices(model, joints)
    limits = joint_limits(model, joints)
    dt = float(model.opt.timestep)
    for _ in range(400):
        set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
        set_arm_ctrl(model, data, ACTIVE_ARM, HOME_Q, GRIPPER_OPEN)
        mujoco.mj_step(model, data)
    rest = data.xpos[cube_id].copy()
    grasp_hit = plane_point(model, data, HEAD, (item["head_uv"][0], item["head_uv"][1]), float(rest[2]))
    place_hit = plane_point(model, data, HEAD, (item["head_uv"][2], item["head_uv"][3]), float(rest[2]))
    if grasp_hit is None or place_hit is None:
        result["reason"] = "視線が平面に交わりません"
        return result

    grasp = np.array([grasp_hit[0], grasp_hit[1], rest[2]])
    place = np.array([place_hit[0], place_hit[1], rest[2]])
    above = 0.12
    grip = 220.0
    waypoints = (
        ("approach", grasp + np.array([0.0, 0.0, above]), GRIPPER_OPEN, 3.0),
        ("descend", grasp, GRIPPER_OPEN, 2.0),
        ("close", grasp, grip, 1.2),
        ("lift", grasp + np.array([0.0, 0.0, above]), grip, 1.8),
        ("carry", place + np.array([0.0, 0.0, above]), grip, 3.0),
        ("lower", place + np.array([0.0, 0.0, 0.004]), grip, 2.0),
        ("open", place + np.array([0.0, 0.0, 0.004]), GRIPPER_OPEN, 0.8),
        ("retreat", place + np.array([0.0, 0.0, above]), GRIPPER_OPEN, 1.2),
    )
    try:
        plan = _solve(mujoco, model, data, site_id, dofs, limits, joints, waypoints)
    except SystemExit as exc:
        result["reason"] = str(exc)
        result["grasp_xy"] = [round(float(grasp[0]), 4), round(float(grasp[1]), 4)]
        result["predicted_place_xy"] = [round(float(place[0]), 4), round(float(place[1]), 4)]
        return result

    q_prev = arm_qpos(model, data, joints)
    lifted = rest.copy()
    right_error = 0.0
    for name, q_goal, gripper, duration in plan:
        nsteps = int(round(duration / dt))
        for i in range(nsteps):
            alpha = 0.5 - 0.5 * np.cos(np.pi * i / max(nsteps - 1, 1))
            q_cmd = q_prev * (1.0 - alpha) + q_goal * alpha
            set_arm_ctrl(model, data, ACTIVE_ARM, q_cmd, gripper)
            set_arm_ctrl(model, data, "right", HOME_Q, GRIPPER_OPEN)
            mujoco.mj_step(model, data)
            right_error = max(right_error, float(np.linalg.norm(arm_qpos(model, data, right_joints) - HOME_Q)))
        q_prev = q_goal
        if name == "lift":
            lifted = data.xpos[cube_id].copy()

    final = data.xpos[cube_id].copy()
    goal = np.array(item["place_xy"], dtype=float)
    lift_height = float(lifted[2] - rest[2])
    place_error = float(np.linalg.norm(final[:2] - goal))
    ok = (
        np.isfinite(final).all()
        and lift_height >= LIFT_MIN
        and place_error <= PLACE_MAX_ERROR
        and final[2] <= rest[2] + CUBE_HALF
        and final[2] <= 0.2
        and right_error <= 0.35
    )
    result.update(
        {
            "ok": bool(ok),
            "lift_height": round(lift_height, 4),
            "place_error": round(place_error, 4),
            "grasp_xy": [round(float(grasp[0]), 4), round(float(grasp[1]), 4)],
            "predicted_place_xy": [round(float(place[0]), 4), round(float(place[1]), 4)],
            "right_error": round(right_error, 4),
            "reason": "" if ok else "成功条件を満たしません",
        }
    )
    return result


if __name__ == "__main__":
    main()
