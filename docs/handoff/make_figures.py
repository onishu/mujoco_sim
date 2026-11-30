#!/usr/bin/env python3
"""引き継ぎ資料の図を、このリポジトリのログと自作の説明図から作る。

論文の図は転載しない。学習ログが無い項目は飛ばす。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def save(image: Image.Image, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    image.save(OUT / name, quality=85)
    print(f"図: {name}", flush=True)


def open_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def fit(image: Image.Image, width: int) -> Image.Image:
    height = int(image.height * width / image.width)
    return image.resize((width, height), Image.BILINEAR)


def strip(items: list[tuple[Path, str]], name: str, width: int = 400) -> None:
    images = [(fit(open_rgb(path), width), caption) for path, caption in items if path.is_file()]
    if len(images) != len(items):
        print(f"飛ばす: {name}（画像が足りない）", flush=True)
        return
    cap_h = 48
    canvas = Image.new("RGB", (width * len(images), images[0][0].height + cap_h), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (image, caption) in enumerate(images):
        x = index * width
        canvas.paste(image, (x, cap_h))
        draw.text((x + 12, 10), caption, fill=(20, 20, 20), font=font(22, bold=True))
    save(canvas, name)


def frame(video: Path, second: float, dest: Path) -> bool:
    if not video.is_file():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", str(second), "-i", str(video), "-frames:v", "1", str(dest)],
        check=True,
    )
    return True


def box(draw: ImageDraw.ImageDraw, xy, text: str, fill, size: int = 22) -> None:
    draw.rounded_rectangle(xy, radius=12, fill=fill, outline=(40, 40, 40), width=2)
    lines = text.split("\n")
    used = font(size, bold=True)
    heights = [draw.textbbox((0, 0), line, font=used)[3] for line in lines]
    total = sum(heights) + 6 * (len(lines) - 1)
    y = xy[1] + (xy[3] - xy[1] - total) / 2
    for line, height in zip(lines, heights):
        width = draw.textbbox((0, 0), line, font=used)[2]
        draw.text((xy[0] + (xy[2] - xy[0] - width) / 2, y), line, fill=(20, 20, 20), font=used)
        y += height + 6


def arrow(draw: ImageDraw.ImageDraw, start, end) -> None:
    draw.line([start, end], fill=(40, 40, 40), width=4)
    draw.polygon([(end[0], end[1]), (end[0] - 12, end[1] - 8), (end[0] - 12, end[1] + 8)], fill=(40, 40, 40))


def overview() -> None:
    image = Image.new("RGB", (1400, 420), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 24), "同じシミュレーションのログを、2つのモデルが別の使い方で読む", fill=(20, 20, 20), font=font(28, bold=True))
    box(draw, (40, 120, 320, 320), "シミュレータ\nMuJoCo\n手本の腕の動き", (226, 236, 246))
    box(draw, (430, 120, 760, 320), "1本のログ\n画像・深度・関節\n・文・画素の正解", (255, 243, 214))
    box(draw, (880, 90, 1340, 200), "VLM\n画素を文で返す\n腕は計算で動かす", (226, 244, 226))
    box(draw, (880, 240, 1340, 350), "VLA\n関節の指令を直接返す\n腕はその指令で動く", (255, 228, 220))
    arrow(draw, (320, 220), (430, 220))
    arrow(draw, (760, 180), (880, 145))
    arrow(draw, (760, 260), (880, 295))
    save(image, "overview.png")


def lora() -> None:
    image = Image.new("RGB", (1400, 460), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 24), "LoRA: 大きなモデルは止め、小さな足し算だけを学習する", fill=(20, 20, 20), font=font(28, bold=True))
    box(draw, (40, 120, 520, 360), "Qwen2.5-VL-3B\n約 37 億個の数値\n今回は更新しない", (226, 236, 246), 24)
    box(draw, (640, 90, 1120, 220), "注意の Q と V に足す小さな行列\nr = 8、学習するのは約 184 万個", (226, 244, 226), 22)
    box(draw, (640, 260, 1120, 390), "視覚エンコーダ\n画像を見る部分は固定", (236, 236, 236), 22)
    arrow(draw, (520, 240), (640, 155))
    draw.text((40, 400), "全体の 0.049% だけを、画素の正解文に合わせる。", fill=(20, 20, 20), font=font(22))
    save(image, "lora.png")


def dagger() -> None:
    image = Image.new("RGB", (1400, 420), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 24), "DAgger: 失敗しそうな途中から、手本に引き継がせる", fill=(20, 20, 20), font=font(28, bold=True))
    box(draw, (40, 140, 420, 300), "1. 学習中の方策が\n30〜170 フレーム動く\nこの区間は保存しない", (255, 228, 220))
    box(draw, (500, 140, 900, 300), "2. 手本が引き継ぐ\n持っていれば運ぶ\n外れていれば掴み直す", (226, 236, 246))
    box(draw, (980, 140, 1360, 300), "3. 成功した手本の\n区間だけを\n次の学習に足す", (226, 244, 226))
    arrow(draw, (420, 220), (500, 220))
    arrow(draw, (900, 220), (980, 220))
    save(image, "dagger.png")


def scene() -> None:
    image = Image.new("RGB", (1100, 820), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 16), "作業台を上から見た配置（単位はメートル）", fill=(20, 20, 20), font=font(28, bold=True))
    draw.text((40, 58), "赤丸は評価で掴む箱の開始位置。青枠は「奥・左・右」の置き位置。", fill=(20, 20, 20), font=font(22))

    def px(x: float, y: float) -> tuple[float, float]:
        return (220 + (x - 0.15) / 0.80 * 720, 680 - (y + 0.45) / 0.90 * 540)

    table = [*px(0.15, 0.45), *px(0.95, -0.45)]
    draw.rectangle(table, fill=(196, 156, 112), outline=(90, 60, 30), width=3)
    robot = px(0.0, 0.0)
    draw.ellipse([robot[0] - 28, robot[1] - 18, robot[0] + 28, robot[1] + 18], fill=(180, 180, 186), outline=(60, 60, 60))
    draw.text((robot[0] - 36, robot[1] + 28), "ロボット", fill=(20, 20, 20), font=font(20, bold=True))
    for x, y in [(0.58, -0.08), (0.58, 0.0), (0.58, 0.08)]:
        c = px(x, y)
        draw.ellipse([c[0] - 8, c[1] - 8, c[0] + 8, c[1] + 8], fill=(190, 40, 40))
    draw.text((px(0.58, 0.08)[0] - 150, px(0.58, 0.08)[1] - 36), "評価の開始", fill=(140, 20, 20), font=font(20, bold=True))
    for x, y, label in [(0.68, 0.14, "左"), (0.68, 0.0, "奥"), (0.68, -0.14, "右")]:
        c = px(x, y)
        draw.rectangle([c[0] - 10, c[1] - 10, c[0] + 10, c[1] + 10], outline=(20, 70, 140), width=3)
        draw.text((c[0] + 16, c[1] - 16), label, fill=(20, 70, 140), font=font(22, bold=True))
    draw.text((40, 760), "+X は奥（右）、+Y は左（上）。学習用の箱は赤丸から 2 cm 以内に置かない。", fill=(20, 20, 20), font=font(22))
    save(image, "scene_top.png")


def depth_pair() -> None:
    import numpy as np

    color_path = ROOT / "outputs/dataset_pick_place/000/images/head/0000.jpg"
    depth_path = ROOT / "outputs/dataset_pick_place/000/depth/head/0000.png"
    if not color_path.is_file() or not depth_path.is_file():
        print("飛ばす: depth_pair", flush=True)
        return
    color = fit(open_rgb(color_path), 520)
    depth = np.array(Image.open(depth_path), dtype=np.float32)
    valid = depth > 0
    shown = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if valid.any():
        near, far = np.percentile(depth[valid], [5, 95])
        gray = np.clip((depth - near) / max(far - near, 1.0), 0, 1)
        shown[valid] = (30 + 200 * (1.0 - gray[valid, None])).astype(np.uint8)
    depth_image = fit(Image.fromarray(shown), 520)
    canvas = Image.new("RGB", (1040, color.height + 48), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), "頭のカラー", fill=(20, 20, 20), font=font(22, bold=True))
    draw.text((532, 8), "同じ瞬間の深度（近いほど明るい）", fill=(20, 20, 20), font=font(22, bold=True))
    canvas.paste(color, (0, 48))
    canvas.paste(depth_image, (520, 48))
    save(canvas, "rgb_and_depth.png")


def main() -> None:
    overview()
    lora()
    dagger()
    scene()
    depth_pair()
    episode = ROOT / "outputs/dataset_pick_place/000/images"
    strip(
        [(episode / name / "0000.jpg", caption) for name, caption in [
            ("head", "頭"), ("left_wrist", "左手首"), ("right_wrist", "右手首")
        ]],
        "cameras_pick_place.png",
    )
    strip(
        [(episode / "head" / name, caption) for name, caption in [
            ("0000.jpg", "開始"), ("0100.jpg", "掴む"), ("0180.jpg", "運ぶ"), ("0260.jpg", "置く")
        ]],
        "expert_pick_place.png",
        width=320,
    )
    color = ROOT / "outputs/dataset_color_pick/001/images/head/0000.jpg"
    stack = ROOT / "outputs/dataset_stack/000/images/head/0000.jpg"
    if color.is_file() and stack.is_file():
        strip(
            [(color, "色を選ぶ（青を掴む例）"), (stack, "積み重ね（赤を青の上へ）")],
            "tasks_other.png",
            width=520,
        )
    tmp = OUT / "_frames"
    jobs = [
        ("vla_smolvla_pick_place_d1_val", "result_pick_place.png", [0, 6, 12, 18], ["開始", "掴む", "運ぶ", "置く"]),
        ("vla_smolvla_color_pick_val", "result_color_pick.png", [0, 6, 12, 18], ["開始", "途中", "途中", "終了"]),
        ("vla_smolvla_stack_d3_val", "result_stack.png", [0, 6, 12, 18], ["開始", "途中", "途中", "終了"]),
    ]
    for folder, name, seconds, captions in jobs:
        video = ROOT / "outputs" / folder / "front.mp4"
        paths = []
        ok = True
        for second in seconds:
            dest = tmp / f"{folder}_{second}.png"
            ok = frame(video, second, dest) and ok
            paths.append(dest)
        if ok:
            strip(list(zip(paths, captions)), name, width=320)
    if tmp.is_dir():
        for path in tmp.iterdir():
            path.unlink()
        tmp.rmdir()


if __name__ == "__main__":
    main()
