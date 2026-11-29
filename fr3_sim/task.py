"""言語つき pick and place の数値。docs/pick_place_experiment.md と揃える。"""

from __future__ import annotations

# 基準の開始位置。単腕の pick and place と同じ。
START_XY = (0.50, 0.00)

# 文は置き位置の左右だけを変える。奥行きは揃える。
SENTENCES = {
    "赤い箱を奥へ置いて": (0.68, 0.00),
    "赤い箱を左へ置いて": (0.68, 0.14),
    "赤い箱を右へ置いて": (0.68, -0.14),
}
CANONICAL_SENTENCE = "赤い箱を奥へ置いて"

# 開始位置を変えるときの候補。置き位置から水平に MIN_SEPARATION 以上離す。
START_XS = (0.46, 0.52, 0.58)
START_YS = (-0.08, 0.00, 0.08)
MIN_SEPARATION = 0.08
# 評価は時刻ではなく開始位置で分ける。評価用は x = 0.58 の 3 か所。
VAL_START_X = 0.58
VAL_STARTS = tuple((VAL_START_X, y) for y in START_YS)
# 学習用は範囲内のランダムな開始位置。評価用の開始位置から VAL_EXCLUSION 以内は使わない。
TRAIN_X_RANGE = (0.44, 0.60)
TRAIN_Y_RANGE = (-0.10, 0.10)
VAL_EXCLUSION = 0.02

LIFT_MIN = 0.05
PLACE_MAX_ERROR = 0.06

# 頭と両手首。正面カメラは確認用で、学習には入れない。
MODEL_CAMERAS = ("head", "left_wrist", "right_wrist")
