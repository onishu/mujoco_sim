#!/usr/bin/env bash
# SmolVLA の DAgger を、評価用 9 本で 6 本以上になるか 3 回まわすまで続ける。
#   scripts/dagger_rounds.sh <task>
# 0 回目の重みは outputs/vla_smolvla_<task>、その評価は outputs/vla_smolvla_<task>_val にあること。
# 途中で止まったら、同じコマンドで続きから動く。
set -euo pipefail
cd "$(dirname "$0")/.."
task="$1"
export MUJOCO_GL=egl
py=.venv_vlm/bin/python

passed() {
  python3 -c "import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if sum(x['ok'] for x in r) >= 6 else 1)" "$1"
}

policy="outputs/vla_smolvla_${task}"
data="outputs/vla_${task}"
sources=("outputs/dataset_${task}")
if passed "${policy}_val/results.json"; then
  echo "${task}: 0 回目で届いています。"
  exit 0
fi
for round in 1 2 3; do
  dagger="outputs/dagger_${task}_${round}"
  next_data="outputs/vla_${task}_d${round}"
  next_policy="outputs/vla_smolvla_${task}_d${round}"
  sources+=("${dagger}")
  if [ ! -f "${next_policy}_val/results.json" ]; then
    scripts/run_limited.sh "dagger_${task}_${round}" "$py" -u scripts/dagger_collect.py --policy "$policy" \
      --dataset "$data" --task "$task" --episodes 200 --seed $((100 * round)) --output "$dagger"
    scripts/run_limited.sh "convert_${task}_d${round}" "$py" -u scripts/convert_vla_dataset.py \
      --dataset "${sources[@]}" --output "$next_data" --force
    scripts/run_limited.sh "train_${task}_d${round}" "$py" -u scripts/train_vla.py --policy smolvla \
      --dataset "$next_data" --init "$policy" --steps 15000 --batch 16 --output "$next_policy"
    scripts/run_limited.sh "eval_${task}_d${round}" "$py" -u scripts/rollout_vla.py --policy "$next_policy" \
      --dataset "$next_data" --source "outputs/dataset_${task}" --split val --output "${next_policy}_val"
  fi
  policy="$next_policy"
  data="$next_data"
  if passed "${policy}_val/results.json"; then
    echo "${task}: DAgger ${round} 回目で届きました。"
    exit 0
  fi
done
echo "${task}: DAgger 3 回でも 6 本に届きません。"
