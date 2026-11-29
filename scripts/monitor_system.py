#!/usr/bin/env python3
"""重いジョブを見張りながら実行する。温度かメモリが限界を超えたら止める。

2 秒ごとに GPU の温度・電力・クロック制限の理由、CPU の温度、空きメモリを CSV に書く。
毎行 fsync するので、PC ごと止まっても直前の値が残る。

    python scripts/monitor_system.py --log outputs/monitor/job.csv -- python scripts/xxx.py ...
"""

from __future__ import annotations

import argparse
import csv
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

GPU_FIELDS = (
    "temperature.gpu",
    "power.draw",
    "clocks.sm",
    "utilization.gpu",
    "memory.used",
    "fan.speed",
    "clocks_event_reasons.active",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--gpu-max", type=float, default=83.0, help="GPU 温度の上限 (°C)")
    parser.add_argument("--cpu-max", type=float, default=85.0, help="CPU 温度の上限 (°C)")
    parser.add_argument("--mem-min-gb", type=float, default=4.0, help="空きメモリの下限 (GB)")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("実行するコマンドがありません")
    return args


def gpu_sample() -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        values = [value.strip() for value in out.split(",")]
        if len(values) == len(GPU_FIELDS):
            return values
    except (OSError, subprocess.TimeoutExpired):
        pass
    return [""] * len(GPU_FIELDS)


def cpu_temp() -> float | None:
    for hwmon in Path("/sys/class/hwmon").iterdir():
        try:
            if (hwmon / "name").read_text().strip() == "k10temp":
                return int((hwmon / "temp1_input").read_text()) / 1000.0
        except OSError:
            continue
    return None


def mem_available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 / 1024
    return float("nan")


def main() -> None:
    args = parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    job = subprocess.Popen(args.command, start_new_session=True)
    reason = ""
    with args.log.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if handle.tell() == 0:
            writer.writerow(["time", *GPU_FIELDS, "cpu_temp", "mem_available_gb"])
        while job.poll() is None:
            gpu = gpu_sample()
            cpu = cpu_temp()
            mem = mem_available_gb()
            writer.writerow([datetime.now().isoformat(timespec="seconds"), *gpu, cpu, round(mem, 2)])
            handle.flush()
            os.fsync(handle.fileno())
            gpu_temp = float(gpu[0]) if gpu[0] not in ("", "[N/A]") else None
            if gpu_temp is not None and gpu_temp >= args.gpu_max:
                reason = f"GPU 温度 {gpu_temp} °C が上限 {args.gpu_max} °C に達しました"
            elif cpu is not None and cpu >= args.cpu_max:
                reason = f"CPU 温度 {cpu} °C が上限 {args.cpu_max} °C に達しました"
            elif mem < args.mem_min_gb:
                reason = f"空きメモリ {mem:.1f} GB が下限 {args.mem_min_gb} GB を下回りました"
            if reason:
                break
            time.sleep(args.interval)
    if reason:
        print(f"見張り: {reason}。ジョブを止めます。", flush=True)
        os.killpg(job.pid, signal.SIGTERM)
        try:
            job.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(job.pid, signal.SIGKILL)
            job.wait()
        sys.exit(3)
    sys.exit(job.returncode)


if __name__ == "__main__":
    main()
