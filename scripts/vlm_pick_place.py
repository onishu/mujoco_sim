#!/usr/bin/env python3
"""評価用の画像を視覚言語モデルに見せ、文に書かれた画素へ腕を動かす。

学習はしない。モデルは頭・両手首の RGB を見て、頭の画像の画素を文で返す。
その画素の頭の深度で位置を決め、既存の逆運動学で掴んで置く。正面カメラは渡さない。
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
    parser.add_argument("--adapter", type=Path, default=None, help="追加学習した LoRA")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    episodes = _val_episodes(args.dataset)
    if args.limit:
        episodes = episodes[: args.limit]
    if not episodes:
        raise SystemExit(f"評価用のログがありません: {args.dataset}")

    args.output.mkdir(parents=True, exist_ok=True)
    predictions = _predict(episodes, args.adapter)
    (args.output / "predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2) + "\n"
    )
    _release_model()

    os.environ.setdefault("MUJOCO_GL", "egl")
    results = [_execute(item) for item in predictions]
    (args.output / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    succeeded = sum(1 for item in results if item["ok"])
    print(f"成功 {succeeded} / {len(results)}")
    for item in results:
        mark = "ok" if item["ok"] else "ng"
        print(
            f"{item['episode']} {mark} {item['sentence']} "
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


def _predict(episodes: list[Path], adapter: Path | None) -> list[dict]:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    predicted = []
    for episode in episodes:
        meta = json.loads((episode / "meta.json").read_text())
        images = [
            Image.open(episode / "images" / name / "0000.jpg").convert("RGB")
            for name in meta["model_cameras"]
        ]
        text = _ask(processor, model, images, _prompt(meta["sentence"]))
        pixels = _parse_pixels(text)
        predicted.append(
            {
                "episode": episode.name,
                "depth": str(episode / "depth" / HEAD / "0000.png"),
                "sentence": meta["sentence"],
                "start_xy": meta["start_xy"],
                "place_xy": meta["place_xy"],
                "raw": text,
                "pixels": None if pixels is None else [pixels[0], pixels[1], pixels[2], pixels[3]],
            }
        )
        print(f"{episode.name} {meta['sentence']}")
        print(text.strip())
        for image in images:
            image.close()
    return predicted


def _prompt(sentence: str) -> str:
    return (
        "1枚目は頭のカメラ、2枚目は左手首、3枚目は右手首です。"
        "座標は1枚目の画素です。左上が原点で、右と下が増える向きです。"
        f"指示は「{sentence}」です。"
        "赤い箱がある画素と、指示を完了するために箱を置く画素を、次の形の1文で答えてください。"
        "箱は (整数, 整数) にあり、置き場所は (整数, 整数) です。"
        "奥は頭の画像の上側、左は左側、右は右側です。置き場所は箱とは別の、空いている台です。"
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


def _parse_pixels(text: str):
    pairs = re.findall(r"\(\s*(\d+(?:\.\d+)?)\s*[,，]\s*(\d+(?:\.\d+)?)\s*\)", text)
    if len(pairs) < 2:
        return None
    coords = [float(value) for pair in pairs[:2] for value in pair]
    if any(value < 0.0 or value > (IMAGE_WIDTH if index % 2 == 0 else IMAGE_HEIGHT) for index, value in enumerate(coords)):
        return None
    return coords


def _release_model() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _execute(item: dict) -> dict:
    import numpy as np
    import mujoco
    from PIL import Image

    from fr3_sim.depth import sample_depth
    from fr3_sim.duo import build_model
    from fr3_sim.scene import CUBE_HALF
    from fr3_sim.task import LIFT_MIN

    result = {
        "episode": item["episode"],
        "sentence": item["sentence"],
        "ok": False,
        "lift_height": None,
        "place_error": None,
        "reason": "",
        "lowered_grasp": False,
    }
    if item["pixels"] is None:
        result["reason"] = "座標を読めませんでした"
        return result

    depth_mm = np.array(Image.open(item["depth"]))
    depth_m = depth_mm.astype(np.float32) / 1000.0
    grasp_uv = (item["pixels"][0] / IMAGE_WIDTH, item["pixels"][1] / IMAGE_HEIGHT)
    place_uv = (item["pixels"][2] / IMAGE_WIDTH, item["pixels"][3] / IMAGE_HEIGHT)
    grasp_depth = sample_depth(depth_m, grasp_uv)
    place_depth = sample_depth(depth_m, place_uv)
    if grasp_depth <= 0.0 or place_depth <= 0.0:
        result["reason"] = "深度が無効です"
        return result

    model = build_model()
    data = mujoco.MjData(model)
    outcome = None
    for lowered in (False, True):
        outcome = _play(
            mujoco,
            model,
            data,
            item,
            grasp_uv,
            place_uv,
            grasp_depth,
            place_depth,
            CUBE_HALF if lowered else 0.0,
        )
        outcome["lowered_grasp"] = lowered
        if outcome["ok"] or outcome["lift_height"] is None:
            break
        if outcome["lift_height"] >= LIFT_MIN:
            break
    result.update(outcome)
    result["reason"] = "" if result["ok"] else result.get("reason") or "成功条件を満たしません"
    return result


def _play(mujoco, model, data, item, grasp_uv, place_uv, grasp_depth, place_depth, grasp_drop):
    import numpy as np

    from collect_pick_place import _solve
    from fr3_sim.duo import ACTIVE_ARM, arm_joints, pinch_site, reset_episode, set_arm_ctrl
    from fr3_sim.ik import arm_dof_indices, arm_qpos, joint_limits
    from fr3_sim.project import depth_point
    from fr3_sim.scene import CUBE_HALF, GRIPPER_OPEN, HOME_Q
    from fr3_sim.task import LIFT_MIN, PLACE_MAX_ERROR

    result = {
        "ok": False,
        "lift_height": None,
        "place_error": None,
        "reason": "",
    }
    reset_episode(model, data, (item["start_xy"][0], item["start_xy"][1]))
    mujoco.mj_forward(model, data)
    grasp_hit = depth_point(model, data, HEAD, grasp_uv, grasp_depth)
    place_hit = depth_point(model, data, HEAD, place_uv, place_depth)
    if grasp_hit is None or place_hit is None:
        result["reason"] = "深度から位置を戻せません"
        return result
    grasp = np.array([grasp_hit[0], grasp_hit[1], grasp_hit[2] - grasp_drop])
    place = np.array([place_hit[0], place_hit[1], place_hit[2] + CUBE_HALF])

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
        result["grasp_xy"] = [round(float(grasp[0]), 4), round(float(grasp[1]), 4), round(float(grasp[2]), 4)]
        result["predicted_place_xyz"] = [round(float(place[0]), 4), round(float(place[1]), 4), round(float(place[2]), 4)]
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
            "grasp_xy": [round(float(grasp[0]), 4), round(float(grasp[1]), 4), round(float(grasp[2]), 4)],
            "predicted_place_xyz": [round(float(place[0]), 4), round(float(place[1]), 4), round(float(place[2]), 4)],
            "right_error": round(right_error, 4),
            "reason": "" if ok else "成功条件を満たしません",
        }
    )
    return result


if __name__ == "__main__":
    main()
