#!/usr/bin/env bash
# 重いジョブを制限つきで動かす。メモリ 24 GB、CPU は 8 スレッド中 6、優先度を下げる。
# 温度とメモリは monitor_system.py が見張り、限界で止める。
#   scripts/run_limited.sh <ログ名> <コマンド...>
set -euo pipefail
cd "$(dirname "$0")/.."
name="$1"
shift
exec systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
  taskset -c 0-5 nice -n 10 \
  python3 scripts/monitor_system.py --log "outputs/monitor/${name}.csv" -- "$@"
