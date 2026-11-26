#!/usr/bin/env python3
"""Pin した MuJoCo Menagerie から FR3 v2 と Robotiq 2F-85 を取得する。"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fr3_sim.paths import MENAGERIE_COMMIT, MENAGERIE_REPO, MENAGERIE_ROOT  # noqa: E402

PACKAGES = ("franka_fr3_v2", "robotiq_2f85")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    marker = MENAGERIE_ROOT / "COMMIT"
    if marker.is_file() and marker.read_text().strip() == MENAGERIE_COMMIT:
        if all((MENAGERIE_ROOT / name).is_dir() for name in PACKAGES):
            print(f"取得済みです: {MENAGERIE_ROOT} ({MENAGERIE_COMMIT[:12]})")
            return

    if MENAGERIE_ROOT.exists():
        shutil.rmtree(MENAGERIE_ROOT)
    MENAGERIE_ROOT.mkdir(parents=True)

    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "menagerie"
        _run(["git", "init", str(clone)])
        _run(["git", "remote", "add", "origin", MENAGERIE_REPO], cwd=clone)
        _run(["git", "fetch", "--depth", "1", "origin", MENAGERIE_COMMIT], cwd=clone)
        _run(["git", "sparse-checkout", "init", "--cone"], cwd=clone)
        _run(["git", "sparse-checkout", "set", *PACKAGES], cwd=clone)
        _run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=clone)
        for name in PACKAGES:
            shutil.copytree(clone / name, MENAGERIE_ROOT / name)

    marker.write_text(MENAGERIE_COMMIT + "\n")
    print(f"取得しました: {MENAGERIE_ROOT} ({MENAGERIE_COMMIT[:12]})")


if __name__ == "__main__":
    main()
