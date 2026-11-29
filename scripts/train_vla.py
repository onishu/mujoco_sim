#!/usr/bin/env python3
"""RGB と左腕の関節指令で、SmolVLA または ACT を学習する。

SmolVLA は視覚エンコーダを固定し、文を入力にします。
ACT は言語を使いません。深度、画像座標、物体の位置はデータに入っていません。
シミュレーションとは別のプロセスで実行します。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_sim.vla_data import REPO_ID  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("smolvla", "act"), required=True)
    parser.add_argument("--dataset", type=Path, default=ROOT / "outputs" / "vla_dataset")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--init", type=Path, default=None, help="学習済みの重みから続ける")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.dataset.is_dir():
        raise SystemExit("先に scripts/convert_vla_dataset.py を実行してください。")
    output = args.output or (ROOT / "outputs" / f"vla_{args.policy}")
    steps = args.steps if args.steps is not None else (2000 if args.policy == "smolvla" else 10000)
    batch_size = args.batch if args.batch is not None else (1 if args.policy == "smolvla" else 4)

    import torch
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_policy_config, make_pre_post_processors
    from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME
    from torch.utils.data import DataLoader

    meta = LeRobotDatasetMetadata(REPO_ID, root=args.dataset)
    cfg = _config(make_policy_config, args.policy)
    dataset = LeRobotDataset(
        REPO_ID,
        root=args.dataset,
        delta_timestamps=resolve_delta_timestamps(cfg, meta),
    )
    if args.init is not None:
        cfg.pretrained_path = args.init
    policy = make_policy(cfg, ds_meta=meta, pretrained_path=args.init)
    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=meta.stats)
    trainable = [param for param in policy.parameters() if param.requires_grad]
    frozen = sum(param.numel() for param in policy.parameters() if not param.requires_grad)
    print(
        f"学習するパラメータ: {sum(param.numel() for param in trainable)}  固定: {frozen}",
        flush=True,
    )
    optimizer = policy.config.get_optimizer_preset().build(_optimizer_params(policy, trainable))
    scheduler_preset = policy.config.get_scheduler_preset()
    scheduler = scheduler_preset.build(optimizer, steps) if scheduler_preset is not None else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True,
        persistent_workers=True,
    )
    policy.train()
    _keep_frozen_eval(policy)
    step = 0
    while step < steps:
        for batch in loader:
            batch = _squeeze_single_step(batch)
            batch = preprocessor(batch)
            loss, details = policy.forward(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_clip = policy.config.get_optimizer_preset().grad_clip_norm
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            step += 1
            if step == 1 or step % 100 == 0 or step == steps:
                extra = ""
                if details.get("l1_loss") is not None:
                    extra = f"  l1 {details['l1_loss']:.4f}"
                print(f"step {step}  loss {float(loss.detach().cpu()):.4f}{extra}", flush=True)
            if step >= steps:
                break
    output.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(output)
    preprocessor.save_pretrained(output, config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json")
    postprocessor.save_pretrained(output, config_filename=f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json")
    print(f"保存: {output}", flush=True)


def _config(make_policy_config, kind: str):
    if kind == "act":
        return make_policy_config(
            "act",
            device="cuda",
            chunk_size=32,
            n_action_steps=16,
            dim_model=256,
            dim_feedforward=1024,
            n_encoder_layers=4,
            n_decoder_layers=1,
            use_vae=False,
            optimizer_lr=1e-4,
            optimizer_lr_backbone=1e-5,
        )
    return make_policy_config(
        "smolvla",
        device="cuda",
        chunk_size=32,
        n_action_steps=32,
        freeze_vision_encoder=True,
        train_expert_only=True,
        load_vlm_weights=True,
        num_vlm_layers=8,
        resize_imgs_with_padding=(256, 256),
        num_steps=10,
    )


def _optimizer_params(policy, trainable):
    if policy.config.type == "act":
        return policy.get_optim_params()
    return trainable


def _squeeze_single_step(batch: dict) -> dict:
    import torch

    for key, value in list(batch.items()):
        single_step = (
            key.startswith("observation.")
            and isinstance(value, torch.Tensor)
            and value.ndim >= 3
            and value.shape[1] == 1
        )
        if single_step:
            batch[key] = value.squeeze(1)
    return batch


def _keep_frozen_eval(policy) -> None:
    model = getattr(policy, "model", None)
    expert = getattr(model, "vlm_with_expert", None)
    if expert is not None:
        expert.set_requires_grad()


if __name__ == "__main__":
    main()
