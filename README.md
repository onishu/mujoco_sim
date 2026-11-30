# mujoco_sim

Franka Research 3 を MuJoCo 上で動かすための環境です。実機へ載せる前の、剛体タスク用のシミュレータです。

単腕では、Robotiq 2F-85 を付けた FR3 が立方体の把持、コンベア、ペグインホールを行います。双腕では左腕だけが立方体を運び、右腕はホームに置きます。方針は [docs/decisions.md](docs/decisions.md)、VLM と VLA で揃える条件は [docs/pick_place_experiment.md](docs/pick_place_experiment.md) にあります。Physical AI を初めて読む人向けの引き継ぎは [docs/handoff/README.md](docs/handoff/README.md) です。

## 環境構築

次のマシンで、この手順の最後まで通しています。

| 項目 | 確認した値 |
|---|---|
| OS | Ubuntu 22.04.5 |
| Python | 3.12.2（3.11 以降なら同じ手順でよい） |
| GPU | NVIDIA GeForce RTX 3060 12GB |
| ドライバ | 565.57.01 |
| MuJoCo | 4.0.1（`requirements.txt` は 3.3 以降） |
| NumPy | 2.5.5 |
| imageio | 2.38.2 |

システムに入っている `nvcc` は CUDA 11.8 ですが、この環境では使いません。MuJoCo の描画はドライバ経由の EGL です。PyTorch もまだ入れません。

### 1. リポジトリを取る

```bash
git clone https://github.com/onishu/mujoco_sim.git
cd mujoco_sim
```

### 2. Python 環境を作る

リポジトリの中に仮想環境を作ります。ベース環境や conda の base には入れません。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

入るものは `mujoco`、`numpy`、`imageio`、`imageio-ffmpeg` です。映像の mp4 は imageio が同梱する ffmpeg で書き出します。システムに ffmpeg を別途入れる必要はありません。

`.venv/` は git の対象外です。

### 3. ロボットモデルを取得する

FR3 とグリッパのメッシュはリポジトリに含めていません。次のコマンドが [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) のコミット `eea4c743` から、必要な2パッケージだけを `third_party/mujoco_menagerie/` にコピーします。

```bash
python scripts/fetch_assets.py
```

取得するもの:

- `franka_fr3_v2`。アーム単体の MJCF。MuJoCo 3.1.3 以降が必要で、この環境の 4.0.1 で読み込める。
- `robotiq_2f85`。Robotiq 2F-85。

どちらも Apache-2.0 です。`third_party/` も git の対象外なので、クローンした直後は必ずこのコマンドを実行します。同じコミットが既にある場合は取り直しません。

### 4. 腕が動くことを確認する

```bash
python scripts/move_arm.py
```

画面は開きません。`MUJOCO_GL` が未設定なら EGL を使います。関節の位置目標を、home、作業台の上、赤い目印の手前、グリッパを閉じる、持ち上げる、home の順に送ります。言語指示は使いません。

成功すると、標準出力に指先の移動範囲とグリッパ関節の変化が出て、`outputs/` に映像ができます。このマシンでは指先が約 0.381 m、グリッパ関節が約 0.629 rad 動きました。移動が 0.2 m 未満、または指がほとんど動かない場合は、スクリプトが異常終了します。

| ファイル | 内容 |
|---|---|
| `outputs/overview_left.mp4` | ロボット左側（+Y）の俯瞰 |
| `outputs/overview_right.mp4` | ロボット右側（-Y）の俯瞰 |
| `outputs/wrist.mp4` | 手首カメラ。指の間から先を見る |
| `outputs/preview.png` | グリッパを閉じた付近の3画面 |

`outputs/` は git の対象外です。

ディスプレイがあるマシンでは、同じ動作を窓で再生できます。こちらは映像を書きません。

```bash
python scripts/move_arm.py --viewer
```

## シーン

シーンの組み立ては `fr3_sim/scene.py` です。ベースの取り付け面が原点です。+X が作業台方向、+Y がロボットから見て左、+Z が上です。

| 名前 | 位置 | 画角 |
|---|---|---|
| `overview_left` | (0.05, 0.90, 1.05) m | 垂直 42°（RealSense D435 相当） |
| `overview_right` | (0.05, -0.90, 1.05) m | 垂直 42° |
| `wrist` | Robotiq `base` 上、指先の `pinch` を見る | 垂直 58°（RealSense D405 相当） |

解像度はどちらも 640×480 です。学習で縮小する前の、実機カメラに近い大きさにしています。

グリッパは Menagerie の FR3 には含まれないので、フランジ体 `fr3v2_link8`（link7 から +Z へ 107 mm）に 2F-85 を固定しています。指の開閉指令は Menagerie と同じで、0 が開き、255 が閉じです。

`python scripts/move_arm.py` の赤い立方体は、カメラの向きを確認するための見た目だけの物体です。接触は無効です。

## 剛体の pick and place

接触のある把持は別コマンドです。一辺 4 cm の赤い立方体を作業台に置き、指先を上から下ろして挟み、奥の青い印まで運んで置きます。言語指示はまだ使いません。

```bash
python scripts/pick_place.py
```

映像は `outputs/pick_place/` に出ます。成功すると、持ち上げた高さと、置き位置からの水平誤差が標準出力に出ます。高さが 5 cm 未満、または水平誤差が 6 cm を超えると異常終了します。

このマシンでは、立方体を約 12 cm 持ち上げ、奥へ約 18 cm 運んで台に戻しています。置き位置のずれは 1 cm 程度です。

## ベルトコンベア

流れる物体の把持は別コマンドです。黒いレーンがロボットの正面を、ロボットから見て右から左（+Y）へ 2.5 cm/s で流れ、4 cm の立方体が乗ってきます。腕は掴み位置の上で待ち、立方体が指の真下に来てから降りて挟みます。置先はレーンの外、奥の青い印です。ベルトは摩擦で回しているのではなく、乗っているあいだ速度を一定にしています。

```bash
python scripts/conveyor_pick.py
```

映像は `outputs/conveyor/` に出ます。掴むまでに 10 cm 以上流れていない、持ち上げが 5 cm 未満、または置き位置の水平誤差が 6 cm を超えると異常終了します。

このマシンでは、立方体が約 23 cm 流れてから掴まれ、約 10 cm 持ち上げてレーンの外へ置いています。置き位置のずれは 3 cm 程度です。

## ペグインホール

組み立ての最初の一歩は、円柱を穴に入れることです。直径 4 cm、高さ 8 cm のペグを挟み、奥の漏斗付きの角穴の上で指を開きます。ペグは穴に落ちて直立します。指は穴に入れません。言語指示はまだ使いません。

```bash
python scripts/peg_in_hole.py
```

映像は `outputs/peg_in_hole/` に出ます。持ち上げが 8 cm 未満、穴からの水平誤差が 1.2 cm を超える、または倒れたり浮いたりすると異常終了します。

このマシンでは、ペグを約 12 cm 持ち上げ、穴からのずれ約 4 mm で直立したまま収まっています。

描画は、白い腕が飛ばない設定にしています。カメラ追従のヘッドライトは切り、定向光を2灯だけ使います。背景は白ではなくグレーのグラデーションです。影を有効にすると白い外装に黒い粒が出るため、影は切って、2灯の明暗で形を出しています。

## 双腕の pick and place

FR3 を2本、公式の Duo マウント位置に置きます。数値は `fr3_sim/duo.py` です。カバーと頭部のメッシュは載せていません。カメラは頭（ZED Mini の垂直 57°）と両手首です。保存する映像には、ロボットの正面から見たものも足します。左腕が赤い立方体を掴んで置き、右腕はホームの関節のままです。置き位置の印は出さず、文で指定します。

```bash
python scripts/duo_pick_place.py
python scripts/duo_pick_place.py --sentence "赤い箱を左へ置いて"
```

映像は `outputs/duo_pick_place/` に出ます。持ち上げが 5 cm 未満、置き位置の水平誤差が 6 cm を超える、または右腕がホームから 0.35 rad 以上離れると異常終了します。

このマシンでは、左腕が立方体を約 10 cm 持ち上げ、3つの文すべてで置き位置のずれは 1 cm 未満です。右腕のずれは約 0.03 rad です。肩が傾いているため、接触中に逆運動学を1歩ずつ解くと腕が持ち上がりません。関節角は接触の前に解いて再生しています。

## タスク

箱を動かすタスクは `fr3_sim/tasks.py` に登録します。どれも同じ双腕シーン、同じカメラ、同じ入出力で、左腕が一辺 4 cm の箱を動かします。成功条件と分割は [docs/pick_place_experiment.md](docs/pick_place_experiment.md) です。

| `--task` | 箱 | 文の例 |
|---|---|---|
| `pick_place` | 赤 | 赤い箱を左へ置いて |
| `color_pick` | 赤、青、緑 | 青い箱を右へ置いて |
| `stack` | 赤、青 | 赤い箱を青い箱の上に置いて |

評価用は、どのタスクも 9 本で固定です。掴む箱の開始位置は x = 0.58 m、y = -0.08、0、0.08 m。学習用の開始位置は x 0.44–0.60 m、y -0.10–0.10 m の乱数で、評価用の開始位置から 2 cm 以内は使いません。掴まない箱が水平に 2 cm 以上動いたら失敗です。

## 言語つきのログ

手本の実行を、VLM 用の画像座標と VLA 用の関節指令として残します。手本は接触の前に関節角を解いて再生します。評価用 9 本と学習用 300 本です。

```bash
python scripts/collect_task.py --task pick_place
```

ログは `outputs/dataset_<task>/` に出ます。画像は 20 fps の JPEG です。同じ画素の深度は `depth/` に、ミリメートルの 16bit PNG で残します。0 はセンサ範囲の外です。頭は 0.10–15 m、手首は 0.07–0.50 m。`actions.csv` の関節は再生した指令で、把持点と置き点は頭と両手首の正規化座標です。画面の外は空欄です。VLA を学習するときは、深度と、この座標の列と `meta.json` の置き位置を読ませません。正面からの映像は確認用で、このログには入れません。各エピソードは `meta.json` を最後に書くので、途中で止まったエピソードは次の実行で取り直します。

このマシンでは、3つのタスクとも手本は 309 本すべて成功します。

## 重いジョブの制限

学習、収集、評価は `scripts/run_limited.sh` から動かします。メモリは 24 GB まで、CPU は 8 スレッドのうち 6 で、優先度を下げます。`scripts/monitor_system.py` が 2 秒ごとに GPU と CPU の温度、空きメモリを `outputs/monitor/<名前>.csv` に書き、GPU 83 °C、CPU 85 °C、空きメモリ 4 GB 未満で止めます。

```bash
scripts/run_limited.sh train_pp .venv_vlm/bin/python -u scripts/train_vla.py --policy smolvla --dataset outputs/vla_pick_place
```

## 視覚言語モデルによる指示

Qwen2.5-VL-3B-Instruct が、最初の RGB（頭と両手首）を見て、頭の画素を1つの文に書きます。その画素の頭の深度で位置を決め、腕は手本と同じ逆運動学で追います。置き位置の指先は、測った面の高さに 2 cm を足します。把持で持ち上げが 5 cm に届かないときは、指先を 2 cm 下げてもう一度動かします。シミュレーションとモデルは GPU を同時に使いません。

モデル用の仮想環境はシミュレーション用とは別にします。PyTorch は CUDA 12.6 のホイールです。

```bash
python3 -m venv .venv_vlm
.venv_vlm/bin/pip install -U pip
.venv_vlm/bin/pip install torch==2.9.1+cu126 torchvision==0.24.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.venv_vlm/bin/pip install -r requirements-vlm.txt
.venv_vlm/bin/python scripts/vlm_pick_place.py
```

`.venv_vlm/` は git の対象外です。プロンプトだけでは、文に書かれた画素が箱を指さず、成功は 0 です。

追加学習は、学習用 300 本の頭の画素を文の正解にして、言語側だけに LoRA を足します。視覚エンコーダは固定します。正解の把持点は箱の中心、置き点は置く面の中心です。

```bash
.venv_vlm/bin/python scripts/train_vlm_lora.py --dataset outputs/dataset_pick_place --epochs 3 --output outputs/vlm_lora_pick_place
.venv_vlm/bin/python scripts/vlm_pick_place.py --dataset outputs/dataset_pick_place --adapter outputs/vlm_lora_pick_place --output outputs/vlm_lora_pick_place_eval
```

## 視覚言語行動モデルによる関節指令

RGB と左腕の関節指令だけを LeRobot の形式にします。深度、画像座標、`meta.json` の置き位置は入れません。画像は 240×320 に縮めます。SmolVLA は文を読み、視覚エンコーダは固定します。ACT は言語を使わない対照です。

```bash
.venv_vlm/bin/python scripts/convert_vla_dataset.py --dataset outputs/dataset_pick_place --output outputs/vla_pick_place
.venv_vlm/bin/python scripts/train_vla.py --policy smolvla --dataset outputs/vla_pick_place --steps 30000 --batch 16 --output outputs/vla_smolvla_pick_place
.venv_vlm/bin/python scripts/rollout_vla.py --policy outputs/vla_smolvla_pick_place --dataset outputs/vla_pick_place --source outputs/dataset_pick_place --split val --output outputs/vla_smolvla_pick_place_val
```

予測した 32 ステップは最後まで使ってから、次の観測を取ります。SmolVLA は区間ごとに乱数から指令を作るので、評価は各エピソードの先頭で同じ乱数種に戻します。評価は 400 フレーム（20 秒）まで動かします。手本は 300 フレームで、それより少し遅い方策が箱を持ったまま打ち切られないようにするためです。採点は、指を閉じているあいだの指先と箱の最短距離も残します。

方策が評価で届かないときは、DAgger で学習用を足します。学習用の開始位置で方策を 30–170 フレームの乱数だけ動かし、そこから手本が引き継ぎます。箱を持っていればそのまま運び、持っていなければ指を開いて 6 cm 上がってから掴み直します。残すのは引き継いだあとの成功した区間だけです。元のデータと合わせて変換し、前の重みから学習を続けます。

```bash
.venv_vlm/bin/python scripts/dagger_collect.py --policy outputs/vla_smolvla_pick_place --dataset outputs/vla_pick_place --task pick_place --episodes 200 --output outputs/dagger_pick_place_1
.venv_vlm/bin/python scripts/convert_vla_dataset.py --dataset outputs/dataset_pick_place outputs/dagger_pick_place_1 --output outputs/vla_pick_place_d1
.venv_vlm/bin/python scripts/train_vla.py --policy smolvla --dataset outputs/vla_pick_place_d1 --init outputs/vla_smolvla_pick_place --steps 15000 --batch 16 --output outputs/vla_smolvla_pick_place_d1
```

重みと変換後のデータは `outputs/` に出ます。

## 結果

評価用 9 本の成功数です。目標は 6 本以上です。

| タスク | SmolVLA | ACT（言語なし） | VLM（LoRA） |
|---|---|---|---|
| `pick_place` | 9（DAgger 1 回） | 2 | 7 |
| `color_pick` | 0（DAgger 3 回） | — | 3 |
| `stack` | 2（DAgger 3 回） | — | 1 |

`pick_place` の SmolVLA は、学習用 300 本で 30000 ステップ学習すると 5 本です。DAgger で 199 本を足し、15000 ステップ続けると 9 本になり、置き位置の誤差は最大 2.8 cm です。ACT は文によらず奥へ置き、成功は文が「奥」の 2 本です。VLM は 3 エポックで 7 本です。失敗した 2 本は開始位置 (0.58, -0.08) で、把持の画素が箱の中心から約 4 cm 外れ、持ち上げられません。右腕は、どの方策でもホームから 0.03 rad 以内です。

`color_pick` と `stack` は、どちらも目標に届きません。DAgger は `scripts/dagger_rounds.sh <task>` で、6 本に届くか 3 回で止めます。`color_pick` の SmolVLA は学習用の開始位置でも成功せず、DAgger のあとは箱を掴んで運びますが、文と違う色の箱を運びます。観測はログと一致し、方策が色と箱を結びつけていません。`stack` の SmolVLA は 0、1、2、2 本と増えます。3 回目の失敗 7 本のうち、3 本は指を閉じず、3 本は下の箱の上まで運んで離さず、1 本は違う箱を運びます。VLM は、`color_pick` で開始位置 y = 0 の 3 本だけ成功し、y = ±0.08 の 6 本は箱を持ち上げません。`stack` では 4 本が持ち上げますが、下の箱から 5–8 cm 外れて台に落ち、成功は 1 本です。

## まだ入れていないもの

- よりきついクリアランスの組み立て、パズル
- 両手での受け渡し
- タオルなどの布。Genesis 側で、単腕の布と双腕の関節動作はすでに動かしている
