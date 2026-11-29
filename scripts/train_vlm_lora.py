#!/usr/bin/env python3
"""学習用の頭の画素で、Qwen2.5-VL-3B に LoRA を足す。

入力は評価と同じく頭と両手首の RGB。正解は頭の画像の画素を含む1文。
視覚エンコーダは固定する。重みは outputs/vlm_lora に出る。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vlm_pick_place import IMAGE_HEIGHT, IMAGE_WIDTH, MODEL_ID, _prompt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "outputs" / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "vlm_lora")
    parser.add_argument("--epochs", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.optim import AdamW
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    output = args.output
    examples = _train_examples(args.dataset)
    if not examples:
        raise SystemExit(f"学習用のログがありません: {args.dataset}")
    print(f"学習用: {len(examples)} 本", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    for name, param in model.named_parameters():
        if "visual" in name:
            param.requires_grad = False
    targets = [
        name
        for name, _ in model.named_modules()
        if name.endswith(("q_proj", "v_proj")) and "visual" not in name
    ]
    model = get_peft_model(
        model,
        LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", target_modules=targets),
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.print_trainable_parameters()

    optimizer = AdamW((param for param in model.parameters() if param.requires_grad), lr=1e-4)
    epochs = args.epochs
    order = random.Random(0)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        order.shuffle(examples)
        for images, prompt, answer in examples:
            batch = _batch(processor, model, images, prompt, answer)
            loss = model(**batch).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (param for param in model.parameters() if param.requires_grad), 1.0
            )
            optimizer.step()
            total += float(loss.detach())
        print(f"epoch {epoch + 1} loss {total / len(examples):.4f}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    print(f"保存: {output}")


def _train_examples(dataset: Path) -> list[tuple]:
    from PIL import Image

    found = []
    for meta_path in sorted(dataset.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("split") != "train":
            continue
        episode = meta_path.parent
        with (episode / "actions.csv").open(newline="") as handle:
            row = next(csv.DictReader(handle))
        grasp = _pixel(row, "head_grasp_u", "head_grasp_v")
        place = _pixel(row, "head_place_u", "head_place_v")
        if grasp is None or place is None:
            raise SystemExit(f"{episode.name} の頭の画素が空です")
        answer = f"箱は ({grasp[0]}, {grasp[1]}) にあり、置き場所は ({place[0]}, {place[1]}) です。"
        images = [
            Image.open(episode / "images" / name / "0000.jpg").convert("RGB")
            for name in meta["model_cameras"]
        ]
        found.append((images, _prompt(meta["sentence"], meta.get("task", "pick_place")), answer))
    return found


def _pixel(row: dict, key_u: str, key_v: str):
    if row[key_u] == "" or row[key_v] == "":
        return None
    return (
        int(round(float(row[key_u]) * IMAGE_WIDTH)),
        int(round(float(row[key_v]) * IMAGE_HEIGHT)),
    )


def _batch(processor, model, images, prompt: str, answer: str):
    import torch

    user = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image} for image in images]
            + [{"type": "text", "text": prompt}],
        }
    ]
    full = user + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    prompt_inputs = processor.apply_chat_template(
        user,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    full_inputs = processor.apply_chat_template(
        full,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_len = prompt_inputs["input_ids"].shape[1]
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inputs["labels"] = labels
    return {
        key: value.to(model.device) if hasattr(value, "to") else value
        for key, value in full_inputs.items()
    }


if __name__ == "__main__":
    main()
