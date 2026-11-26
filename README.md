# mujoco_sim

Franka Research 3（単腕）を MuJoCo 上で動かすための環境です。実機へ載せる前の、剛体タスク用のシミュレータです。

いまできることは、Robotiq 2F-85 を付けた FR3 を位置制御で動かし、左右の俯瞰カメラと手首カメラの映像を保存することです。言語指示、把持、双腕、布はまだ入れていません。

## セットアップ

Ubuntu 22.04、Python 3.11 以降で確認しています。システムに入っている CUDA ツールキットは使いません。MuJoCo の描画はドライバ経由の EGL です。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_assets.py
```

`fetch_assets.py` は [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) のコミット `eea4c743` から、次の2モデルだけを `third_party/mujoco_menagerie/` に置きます。

- `franka_fr3_v2`（アーム単体。MuJoCo 3.1.3 以降）
- `robotiq_2f85`

メッシュはリポジトリには含めません。両方とも Apache-2.0 です。

## 腕を動かす

```bash
python scripts/move_arm.py
```

関節目標を home → 作業台の上 → 赤い目印の手前 → グリッパを閉じる → 持ち上げる → home の順に送ります。画面は開きません。映像は `outputs/` に出ます。

| ファイル | 内容 |
|---|---|
| `outputs/overview_left.mp4` | ロボット左側（+Y）の俯瞰 |
| `outputs/overview_right.mp4` | ロボット右側（-Y）の俯瞰 |
| `outputs/wrist.mp4` | 手首カメラ。指の間から先を見る |
| `outputs/preview.png` | グリッパを閉じた付近の3画面 |

ディスプレイがあるマシンでは、同じ動作を窓で再生できます。

```bash
python scripts/move_arm.py --viewer
```

## シーン

ベース取り付け面が原点です。+X が作業台方向、+Y がロボットから見て左、+Z が上です。

| 名前 | 位置 | 画角 |
|---|---|---|
| `overview_left` | (0.05, 0.90, 1.05) m | 垂直 42°（RealSense D435 相当） |
| `overview_right` | (0.05, -0.90, 1.05) m | 垂直 42° |
| `wrist` | Robotiq `base` 上、指先の `pinch` を見る | 垂直 58°（RealSense D405 相当） |

解像度はどちらも 640×480 です。学習で縮小する前の、実機カメラに近い大きさにしています。

グリッパは Menagerie の FR3 には含まれないので、フランジ体 `fr3v2_link8`（link7 から +Z へ 107 mm）に 2F-85 を固定しています。指の開閉指令は Menagerie と同じで、0 が開き、255 が閉じです。

作業台と赤い立方体は、カメラの向きを確認するための見た目だけの物体です。接触は無効です。

方針の記録は [docs/decisions.md](docs/decisions.md) にあります。
