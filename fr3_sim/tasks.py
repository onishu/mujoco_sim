"""左腕で箱を動かすタスクの登録。配置、文、目標、成功判定をタスクごとに持つ。

どのタスクも一辺 4 cm の箱を掴み、台か別の箱の上に置く。
VLM が書く置き点は、置く面（台の上面か、下になる箱の上面）の中心です。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fr3_sim.duo import CUBE_RGBA
from fr3_sim.scene import CUBE_HALF
from fr3_sim.task import (
    LIFT_MIN,
    MIN_SEPARATION,
    PLACE_MAX_ERROR,
    SENTENCES,
    TRAIN_X_RANGE,
    TRAIN_Y_RANGE,
    VAL_EXCLUSION,
    VAL_STARTS,
)

BLUE_RGBA = (0.15, 0.35, 0.85, 1.0)
GREEN_RGBA = (0.15, 0.60, 0.25, 1.0)

# 掴まない箱が水平にこれ以上動いたら失敗。
DISTURB_MAX = 0.02
# 積み重ねは、下の箱の中心からこの水平距離以内で、高さが箱1個分の上。
STACK_XY_MAX = 0.025
STACK_Z_TOLERANCE = 0.01
# 箱どうしの最小間隔。開いた指が隣の箱に当たらない距離。
BOX_SEPARATION = 0.10

DIRECTIONS = {"奥": (0.68, 0.00), "左": (0.68, 0.14), "右": (0.68, -0.14)}
DIRECTION_HINT = "奥は頭の画像の上側、左は左側、右は右側です。置き場所は箱とは別の、空いている台です。"


@dataclass(frozen=True)
class Case:
    sentence: str
    starts: dict
    target: str
    split: str
    place_xy: tuple | None = None
    base: str | None = None
    extra: dict = field(default_factory=dict)


class Task:
    name = ""
    boxes: tuple = ()
    hint = ""

    def val_cases(self) -> list[Case]:
        raise NotImplementedError

    def train_case(self, rng: np.random.Generator, index: int) -> Case | None:
        raise NotImplementedError

    def train_cases(self, count: int, seed: int) -> list[Case]:
        rng = np.random.default_rng(seed)
        cases = []
        while len(cases) < count:
            case = self.train_case(rng, len(cases))
            if case is not None:
                cases.append(case)
        return cases


def goal_surface(case: Case, rest: dict) -> tuple[np.ndarray, float]:
    """置く面の中心の水平位置と、その面の高さ。"""
    if case.base is not None:
        base = rest[case.base]
        return np.array(base[:2], dtype=float), float(base[2]) + CUBE_HALF
    return np.array(case.place_xy, dtype=float), float(rest[case.target][2]) - CUBE_HALF


def expert_points(case: Case, rest: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """専門家の把持点、置くときの指先、VLM が書く置き点。"""
    grasp = np.array(rest[case.target], dtype=float)
    xy, surface = goal_surface(case, rest)
    place = np.array([xy[0], xy[1], surface + CUBE_HALF])
    label = np.array([xy[0], xy[1], surface])
    return grasp, place, label


def score(case: Case, rest: dict, final: dict, lift_height: float, right_peak: float) -> dict:
    """成功条件。rest と final は本体名から位置。"""
    target = np.asarray(final[case.target], dtype=float)
    finite = all(np.isfinite(np.asarray(value)).all() for value in final.values())
    disturbed = 0.0
    for name, start in rest.items():
        if name == case.target:
            continue
        moved = float(np.linalg.norm(np.asarray(final[name])[:2] - np.asarray(start)[:2]))
        disturbed = max(disturbed, moved)
    if case.base is not None:
        base = np.asarray(final[case.base], dtype=float)
        place_error = float(np.linalg.norm(target[:2] - base[:2]))
        placed = (
            place_error <= STACK_XY_MAX
            and abs(float(target[2]) - (float(base[2]) + 2 * CUBE_HALF)) <= STACK_Z_TOLERANCE
        )
    else:
        place_error = float(np.linalg.norm(target[:2] - np.asarray(case.place_xy)))
        placed = (
            place_error <= PLACE_MAX_ERROR
            and float(target[2]) <= float(rest[case.target][2]) + CUBE_HALF
            and float(target[2]) <= 0.2
        )
    ok = (
        finite
        and lift_height >= LIFT_MIN
        and placed
        and disturbed <= DISTURB_MAX
        and right_peak <= 0.35
    )
    return {
        "ok": bool(ok),
        "lift_height": round(float(lift_height), 4),
        "place_error": round(place_error, 4),
        "disturbed": round(disturbed, 4),
        "final_xy": [round(float(target[0]), 4), round(float(target[1]), 4)],
        "final_z": round(float(target[2]), 4),
    }


def _near_val(xy) -> bool:
    return min(np.linalg.norm(np.asarray(xy) - np.asarray(val)) for val in VAL_STARTS) < VAL_EXCLUSION


def _uniform(rng, x_range, y_range) -> tuple[float, float]:
    return (float(rng.uniform(*x_range)), float(rng.uniform(*y_range)))


def _far(point, others, distance) -> bool:
    return all(np.linalg.norm(np.asarray(point) - np.asarray(other)) >= distance for other in others)


class PickPlace(Task):
    """赤い箱を文の向きの台へ置く。"""

    name = "pick_place"
    boxes = (("cube", CUBE_RGBA),)
    hint = DIRECTION_HINT

    def val_cases(self) -> list[Case]:
        cases = []
        for x, y in VAL_STARTS:
            for sentence, place in SENTENCES.items():
                cases.append(Case(sentence, {"cube": (x, y)}, "cube", "val", place_xy=place))
        return cases

    def train_case(self, rng, index):
        sentence, place = list(SENTENCES.items())[index % len(SENTENCES)]
        start = _uniform(rng, TRAIN_X_RANGE, TRAIN_Y_RANGE)
        if _near_val(start) or not _far(start, [place], MIN_SEPARATION):
            return None
        return Case(sentence, {"cube": start}, "cube", "train", place_xy=place)


COLOR_WORDS = {"red": "赤い箱", "blue": "青い箱", "green": "緑の箱"}
# 色を選ぶタスクの、掴まない2個の評価用の位置。
COLOR_VAL_OTHERS = ((0.46, -0.09), (0.46, 0.09))
OTHER_X_RANGE = (0.42, 0.62)
OTHER_Y_RANGE = (-0.14, 0.14)


class ColorPick(Task):
    """赤・青・緑の箱から、文が指す色を、文の向きの台へ置く。"""

    name = "color_pick"
    boxes = (("red", CUBE_RGBA), ("blue", BLUE_RGBA), ("green", GREEN_RGBA))
    hint = "台には赤、青、緑の箱があります。" + DIRECTION_HINT

    @staticmethod
    def sentence(color: str, direction: str) -> str:
        return f"{COLOR_WORDS[color]}を{direction}へ置いて"

    def val_cases(self) -> list[Case]:
        colors = list(COLOR_WORDS)
        directions = list(DIRECTIONS)
        cases = []
        for i, start in enumerate(VAL_STARTS):
            for j, direction in enumerate(directions):
                target = colors[(i + j) % 3]
                others = [color for color in colors if color != target]
                starts = {target: start, others[0]: COLOR_VAL_OTHERS[0], others[1]: COLOR_VAL_OTHERS[1]}
                cases.append(
                    Case(
                        self.sentence(target, direction),
                        starts,
                        target,
                        "val",
                        place_xy=DIRECTIONS[direction],
                    )
                )
        return cases

    def train_case(self, rng, index):
        colors = list(COLOR_WORDS)
        target = colors[index % 3]
        direction = list(DIRECTIONS)[(index // 3) % 3]
        place = DIRECTIONS[direction]
        start = _uniform(rng, TRAIN_X_RANGE, TRAIN_Y_RANGE)
        if _near_val(start) or not _far(start, [place], MIN_SEPARATION):
            return None
        starts = {target: start}
        for color in colors:
            if color == target:
                continue
            for _ in range(100):
                other = _uniform(rng, OTHER_X_RANGE, OTHER_Y_RANGE)
                if _far(other, starts.values(), BOX_SEPARATION) and _far(other, [place], MIN_SEPARATION):
                    starts[color] = other
                    break
            else:
                return None
        return Case(self.sentence(target, direction), starts, target, "train", place_xy=place)


STACK_SENTENCES = {
    "赤い箱を青い箱の上に置いて": ("red", "blue"),
    "青い箱を赤い箱の上に置いて": ("blue", "red"),
}
# 積み重ねの、下になる箱の評価用の位置。
STACK_VAL_BASES = ((0.46, 0.10), (0.46, -0.10), (0.68, 0.0))
BASE_X_RANGE = (0.44, 0.68)
BASE_Y_RANGE = (-0.14, 0.14)


class Stack(Task):
    """文が指す箱を、もう一方の箱の上に載せる。"""

    name = "stack"
    boxes = (("red", CUBE_RGBA), ("blue", BLUE_RGBA))
    hint = "台には赤と青の箱があります。置き場所は、下になる箱の上面の中心です。"

    def val_cases(self) -> list[Case]:
        sentences = list(STACK_SENTENCES)
        cases = []
        for i, start in enumerate(VAL_STARTS):
            for j, base_xy in enumerate(STACK_VAL_BASES):
                sentence = sentences[(i + j) % 2]
                target, base = STACK_SENTENCES[sentence]
                cases.append(Case(sentence, {target: start, base: base_xy}, target, "val", base=base))
        return cases

    def train_case(self, rng, index):
        sentence = list(STACK_SENTENCES)[index % 2]
        target, base = STACK_SENTENCES[sentence]
        start = _uniform(rng, TRAIN_X_RANGE, TRAIN_Y_RANGE)
        base_xy = _uniform(rng, BASE_X_RANGE, BASE_Y_RANGE)
        if _near_val(start) or not _far(start, [base_xy], BOX_SEPARATION):
            return None
        return Case(sentence, {target: start, base: base_xy}, target, "train", base=base)


TASKS = {task.name: task for task in (PickPlace(), ColorPick(), Stack())}


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise SystemExit(f"タスクがありません: {name}。候補: {', '.join(TASKS)}")
    return TASKS[name]


def case_to_meta(task: Task, case: Case) -> dict:
    return {
        "task": task.name,
        "sentence": case.sentence,
        "target": case.target,
        "base": case.base,
        "starts": {name: [float(xy[0]), float(xy[1])] for name, xy in case.starts.items()},
        "start_xy": [float(case.starts[case.target][0]), float(case.starts[case.target][1])],
        "place_xy": None if case.place_xy is None else [float(case.place_xy[0]), float(case.place_xy[1])],
        "split": case.split,
    }


def meta_to_case(meta: dict) -> tuple[Task, Case]:
    task = get_task(meta.get("task", "pick_place"))
    starts = meta.get("starts") or {"cube": meta["start_xy"]}
    place = meta.get("place_xy")
    case = Case(
        meta["sentence"],
        {name: tuple(xy) for name, xy in starts.items()},
        meta.get("target", "cube"),
        meta["split"],
        place_xy=None if place is None or meta.get("base") else tuple(place),
        base=meta.get("base"),
    )
    return task, case
