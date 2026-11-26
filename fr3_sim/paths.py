"""リポジトリ内のパス。"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MENAGERIE_ROOT = REPO_ROOT / "third_party" / "mujoco_menagerie"
FR3_XML = MENAGERIE_ROOT / "franka_fr3_v2" / "fr3v2.xml"
ROBOTIQ_XML = MENAGERIE_ROOT / "robotiq_2f85" / "2f85.xml"
ASSET_COMMIT_FILE = MENAGERIE_ROOT / "COMMIT"

# google-deepmind/mujoco_menagerie のこのコミットを正とする。
MENAGERIE_COMMIT = "eea4c7431b63da8278b0ff31638e0b0e941cec0e"
MENAGERIE_REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"


def assets_ready() -> bool:
    recorded = ASSET_COMMIT_FILE.read_text().strip() if ASSET_COMMIT_FILE.is_file() else ""
    return recorded == MENAGERIE_COMMIT and FR3_XML.is_file() and ROBOTIQ_XML.is_file()
