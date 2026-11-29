# mujoco_sim

Franka Research 3 を MuJoCo 上で動かすための環境です。実機へ載せる前の、剛体タスク用のシミュレータです。

単腕では、Robotiq 2F-85 を付けた FR3 が立方体の把持、コンベア、ペグインホールを行います。双腕では左腕だけが立方体を運び、右腕はホームに置きます。方針は [docs/decisions.md](docs/decisions.md)、VLM と VLA で揃える条件は [docs/pick_place_experiment.md](docs/pick_place_experiment.md) にあります。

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

## 言語つきのログ

同じ実行を、VLM 用の画像座標と VLA 用の関節指令として残します。開始位置は x が 0.46、0.52、0.58 m、y が -0.08、0、0.08 m。文は3つです。x = 0.58 m は `split` が `val` で、学習には使いません。

```bash
python scripts/collect_pick_place.py
```

ログは `outputs/dataset/` に出ます。画像は 20 fps の JPEG です。同じ画素の深度は `depth/` に、ミリメートルの 16bit PNG で残します。0 はセンサ範囲の外です。頭は 0.10–15 m、手首は 0.07–0.50 m。`actions.csv` の関節は再生した指令で、把持点と置き点は頭と両手首の正規化座標です。画面の外は空欄です。VLA を学習するときは、深度と、この座標の列と `meta.json` の置き位置を読ませません。正面からの映像は確認用で、このログには入れません。

このマシンでは 27 本すべて成功し、持ち上げは 10 cm 以上、置き位置のずれは最大 1.4 cm です。うち 9 本が評価用です。

## 視覚言語モデルによる指示

Qwen2.5-VL-3B-Instruct が、最初の RGB（頭と両手首）を見て、頭の画素を1つの文に書きます。その画素の頭の深度で位置を決め、腕は既存の逆運動学で追います。置き位置の指先は、測った台の高さに 2 cm を足します。把持で持ち上げが 5 cm に届かないときは、指先を 2 cm 下げてもう一度動かします。シミュレーションとモデルは GPU を同時に使いません。

モデル用の仮想環境はシミュレーション用とは別にします。PyTorch は CUDA 12.6 のホイールです。

```bash
python3 -m venv .venv_vlm
.venv_vlm/bin/pip install -U pip
.venv_vlm/bin/pip install torch==2.9.1+cu126 torchvision==0.24.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.venv_vlm/bin/pip install -r requirements-vlm.txt
.venv_vlm/bin/python scripts/vlm_pick_place.py
```

`.venv_vlm/` は git の対象外です。結果は `outputs/vlm_pick_place/` に出ます。

プロンプトだけでは、文に書かれた画素が箱を指しません。このマシンでは成功は 0 です。

追加学習は、学習用 18 本の頭の画素を文の正解にして、言語側だけに LoRA を足します。視覚エンコーダは固定します。

```bash
.venv_vlm/bin/python scripts/train_vlm_lora.py
.venv_vlm/bin/python scripts/vlm_pick_place.py --adapter outputs/vlm_lora --output outputs/vlm_lora_eval
```

重みは `outputs/vlm_lora/` に出ます。このマシンでは、置き場所の画素は3つの文どおりになります。把持の画素は箱の近くですが、9本とも箱を持ち上げられず、成功は 0 です。

## 視覚言語行動モデルによる関節指令

学習用 18 本の RGB と、左腕の関節指令だけを LeRobot の形式にします。深度、画像座標、`meta.json` の置き位置は入れません。画像は 240×320 に縮めます。SmolVLA は文を読み、視覚エンコーダは固定します。ACT は言語を使いません。シミュレーションとは別プロセスで学習します。

```bash
.venv_vlm/bin/python scripts/convert_vla_dataset.py
.venv_vlm/bin/python scripts/train_vla.py --policy act
.venv_vlm/bin/python scripts/train_vla.py --policy smolvla --steps 20000 --batch 16 --output outputs/vla_smolvla_20k
.venv_vlm/bin/python scripts/rollout_vla.py --policy outputs/vla_act --split val --output outputs/vla_act_val
.venv_vlm/bin/python scripts/rollout_vla.py --policy outputs/vla_smolvla_20k --split train --no-video --output outputs/vla_smolvla_20k_train
.venv_vlm/bin/python scripts/rollout_vla.py --policy outputs/vla_smolvla_20k --split val --output outputs/vla_smolvla_20k_val
```

重みと変換後のデータは `outputs/` に出ます。予測した 32 ステップは最後まで使ってから、次の観測を取ります。途中で観測し直すと指が箱から外れます。SmolVLA は区間ごとに乱数から指令を作るので、評価は各エピソードの先頭で同じ乱数種に戻します。成功は、持ち上げ 5 cm 以上、置き位置の水平誤差 6 cm 以下、台の上に戻ることです。

採点は、指を閉じているあいだの指先と箱の最短距離も残します。掴み損ねと置き間違いを分けるためです。

このマシンでは、ACT を 10000 ステップ、バッチ 4 で学習しました。学習用 18 本の成功は 2 本です。言語を読まないので、開始位置ごとに3つの文で同じ動きをします。y = 0 から始める 6 本は箱を掴めません。評価用 9 本はどれも持ち上げず、成功は 0 です。

SmolVLA は 20000 ステップ、バッチ 16 で学習しました（約 85 分）。学習用 18 本はすべて成功し、置き位置は3つの文どおりに分かれます。誤差は最大 2.2 cm です。評価用 9 本は、指を閉じた位置が箱から 2〜6 cm ずれて掴めず、成功は 0 です。学習した開始位置の x は 0.46 m と 0.52 m だけで、評価の 0.58 m はその外側です。右腕は、どちらの方策でもホームから 0.03 rad 以内です。

## まだ入れていないもの

- よりきついクリアランスの組み立て、パズル
- 評価用 9 本が成功条件を満たすまで方策を改善すること
- タオルなどの布。Genesis 側で、単腕の布と双腕の関節動作はすでに動かしている
