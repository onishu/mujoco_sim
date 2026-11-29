"""FR3 Duo に 2F-85 を2台載せたシーン。

取り付け位置は Menagerie の franka_fr3_duo（franka_description v2.9.0）から写す。
腕のメッシュは取得済みの franka_fr3_v2。カバーと頭部のメッシュは載せていない。
マウント原点が世界原点。+X が作業台、+Y が左腕側、+Z が上。
"""

from __future__ import annotations

import numpy as np
import mujoco

from fr3_sim.paths import FR3_XML, ROBOTIQ_XML, assets_ready
from fr3_sim.scene import (
    CUBE_HALF,
    GRIPPER_OPEN,
    HOME_Q,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    WRIST_FOVY_DEG,
    WRIST_POS,
    WRIST_TARGET,
    look_xyaxes,
)
from fr3_sim.task import START_XY

# 公式モデルのマウント本体は原点から +Z に 30.814 mm。腕の位置はその本体座標系。
MOUNT_Z = 0.030814
LEFT_IN_MOUNT = (0.037, 0.05018, 0.05)
RIGHT_IN_MOUNT = (0.037, -0.05018, 0.05)
LEFT_QUAT = (0.865807, -0.436878, 0.0222879, -0.242939)
RIGHT_QUAT = (0.865807, 0.436878, 0.0222879, 0.242939)

ARMS = ("left", "right")
ACTIVE_ARM = "left"

# 公式モデルの head_camera サイト。マウント本体の上、head_link からさらにこの位置。
# サイトの +X がレンズ前方、+Z が上。MuJoCo のカメラは -Z を見るので、軸を合わせて置く。
HEAD_IN_MOUNT = (0.0424638, -0.014113, 0.167 + 0.223526)
HEAD_SITE_QUAT = (0.93667, 0.0, 0.350214, 0.0)
# ZED Mini の垂直画角。データシートの最大値。
HEAD_FOVY_DEG = 57.0
# 学習には入れない。ロボットの正面（作業台の向こう）から見た確認用。
FRONT_POS = (2.20, 0.0, 1.20)
FRONT_TARGET = (0.40, 0.0, 0.45)
FRONT_FOVY_DEG = 55.0

SENSOR_CAMERAS = ("head", "left_wrist", "right_wrist")
RECORD_CAMERAS = SENSOR_CAMERAS + ("front",)
# 視線方向の距離。範囲外は測れない。頭は ZED Mini、手首は D405。
DEPTH_RANGE_M = {
    "head": (0.10, 15.0),
    "left_wrist": (0.07, 0.50),
    "right_wrist": (0.07, 0.50),
}


def arm_joints(arm: str) -> tuple[str, ...]:
    return tuple(f"{arm}_fr3v2_joint{i}" for i in range(1, 8))


def gripper_actuator(arm: str) -> str:
    return f"{arm}_robotiq_fingers_actuator"


def pinch_site(arm: str) -> str:
    return f"{arm}_robotiq_pinch"


def _world_pos(local: tuple[float, float, float]) -> list[float]:
    return [local[0], local[1], local[2] + MOUNT_Z]


def _head_xyaxes() -> np.ndarray:
    """頭部サイトの +X を視線、+Z を画像の上にする。"""
    w, x, y, z = HEAD_SITE_QUAT
    site = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    forward = site[:, 0]
    up = site[:, 2]
    cam_z = -forward
    cam_y = up - cam_z * float(np.dot(up, cam_z))
    cam_y = cam_y / np.linalg.norm(cam_y)
    cam_x = np.cross(cam_y, cam_z)
    return np.concatenate([cam_x, cam_y])


def _arm_spec() -> mujoco.MjSpec:
    if not assets_ready():
        raise FileNotFoundError(
            "Menagerie のモデルがありません。先に python scripts/fetch_assets.py を実行してください。"
        )
    arm = mujoco.MjSpec.from_file(str(FR3_XML))
    arm.option.impratio = 10
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    gripper = mujoco.MjSpec.from_file(str(ROBOTIQ_XML))
    flange = arm.body("fr3v2_link8")
    attachment = flange.add_site(
        name="attachment_site",
        pos=[0.0, 0.0, 0.0],
        size=[0.002, 0.002, 0.002],
        group=4,
    )
    arm.attach(gripper, site=attachment, prefix="robotiq_")
    for body_a, body_b in (
        ("fr3v2_link7", "robotiq_base"),
        ("fr3v2_link7", "robotiq_base_mount"),
        ("fr3v2_link6", "robotiq_base"),
        ("fr3v2_link8", "robotiq_base"),
    ):
        arm.add_exclude(bodyname1=body_a, bodyname2=body_b)
    arm.body("robotiq_base").add_camera(
        name="wrist",
        pos=list(WRIST_POS),
        xyaxes=look_xyaxes(WRIST_POS, WRIST_TARGET).tolist(),
        fovy=WRIST_FOVY_DEG,
        resolution=[IMAGE_WIDTH, IMAGE_HEIGHT],
    )
    return arm


CUBE_RGBA = (0.85, 0.2, 0.15, 1.0)
# 物体の本体名と色。既定は赤い立方体 1 個。
DEFAULT_BOXES = (("cube", CUBE_RGBA),)


def build_spec(boxes: tuple = DEFAULT_BOXES) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.timestep = 0.002

    mounts = {
        "left": (_world_pos(LEFT_IN_MOUNT), LEFT_QUAT),
        "right": (_world_pos(RIGHT_IN_MOUNT), RIGHT_QUAT),
    }
    for arm, (pos, quat) in mounts.items():
        mount = spec.worldbody.add_body(name=f"{arm}_mount", pos=pos, quat=list(quat))
        site = mount.add_site(
            name=f"{arm}_arm_site",
            pos=[0.0, 0.0, 0.0],
            size=[0.002, 0.002, 0.002],
            group=4,
        )
        spec.attach(_arm_spec(), site=site, prefix=f"{arm}_")
        spec.add_exclude(bodyname1="world", bodyname2=f"{arm}_fr3v2_link0")
        spec.add_exclude(bodyname1="world", bodyname2=f"{arm}_fr3v2_link1")

    headlight = spec.visual.headlight
    headlight.active = 0
    headlight.ambient[:] = [0.0, 0.0, 0.0]
    headlight.diffuse[:] = [0.0, 0.0, 0.0]
    headlight.specular[:] = [0.0, 0.0, 0.0]
    spec.visual.rgba.haze[:] = [0.40, 0.44, 0.48, 1.0]
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.55, 0.58, 0.62],
        rgb2=[0.25, 0.28, 0.32],
        width=512,
        height=3072,
    )

    world = spec.worldbody
    world.add_light(
        name="key",
        pos=[0.6, -0.4, 1.8],
        dir=[0.25, 0.35, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.55, 0.55, 0.52],
        ambient=[0.22, 0.22, 0.23],
        specular=[0.04, 0.04, 0.04],
        castshadow=0,
    )
    world.add_light(
        name="fill",
        pos=[-0.2, 0.8, 1.4],
        dir=[-0.15, -0.45, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.22, 0.22, 0.24],
        ambient=[0.0, 0.0, 0.0],
        specular=[0.0, 0.0, 0.0],
        castshadow=0,
    )
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, -0.001],
        size=[0.0, 0.0, 0.01],
        rgba=[0.45, 0.47, 0.50, 1.0],
        contype=0,
        conaffinity=0,
    )
    world.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.55, 0.0, -0.02],
        size=[0.40, 0.45, 0.02],
        rgba=[0.48, 0.36, 0.24, 1.0],
        contype=1,
        conaffinity=1,
        condim=4,
        friction=[1.0, 0.005, 0.0001],
    )
    for index, (name, rgba) in enumerate(boxes):
        box = world.add_body(
            name=name, pos=[START_XY[0], START_XY[1] + 0.1 * index, CUBE_HALF + 0.01]
        )
        box.add_freejoint(name=f"{name}_free")
        box.add_geom(
            name=f"{name}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
            mass=0.08,
            rgba=list(rgba),
            condim=4,
            friction=[1.4, 0.02, 0.001],
        )
    head_pos = _world_pos(HEAD_IN_MOUNT)
    world.add_camera(
        name="head",
        pos=head_pos,
        xyaxes=_head_xyaxes().tolist(),
        fovy=HEAD_FOVY_DEG,
        resolution=[IMAGE_WIDTH, IMAGE_HEIGHT],
    )
    world.add_camera(
        name="front",
        pos=list(FRONT_POS),
        xyaxes=look_xyaxes(FRONT_POS, FRONT_TARGET).tolist(),
        fovy=FRONT_FOVY_DEG,
        resolution=[IMAGE_WIDTH, IMAGE_HEIGHT],
    )
    spec.visual.global_.offwidth = IMAGE_WIDTH
    spec.visual.global_.offheight = IMAGE_HEIGHT
    return spec


def build_model(boxes: tuple = DEFAULT_BOXES) -> mujoco.MjModel:
    return build_spec(boxes).compile()


def reset_episode(model: mujoco.MjModel, data: mujoco.MjData, start_xy: tuple[float, float]) -> None:
    """データと立方体の位置を戻す。モデルは作り直さない。"""
    reset_boxes(model, data, {"cube": start_xy})


def reset_boxes(model: mujoco.MjModel, data: mujoco.MjData, starts: dict) -> None:
    """データと各物体の位置を戻す。starts は本体名から (x, y)。"""
    mujoco.mj_resetData(model, data)
    park_home(model, data)
    for name, start_xy in starts.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
        qadr = int(model.jnt_qposadr[joint_id])
        data.qpos[qadr : qadr + 3] = [start_xy[0], start_xy[1], CUBE_HALF + 0.01]
        data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        vadr = int(model.jnt_dofadr[joint_id])
        data.qvel[vadr : vadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def apply_arm_qpos(model: mujoco.MjModel, data: mujoco.MjData, arm: str, q: np.ndarray) -> None:
    for name, value in zip(arm_joints(arm), q, strict=True):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint_id]] = value


def set_arm_ctrl(
    model: mujoco.MjModel, data: mujoco.MjData, arm: str, q: np.ndarray, gripper: float
) -> None:
    for name, value in zip(arm_joints(arm), q, strict=True):
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.ctrl[actuator_id] = value
    gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, gripper_actuator(arm))
    data.ctrl[gripper_id] = gripper


def park_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    for arm in ARMS:
        apply_arm_qpos(model, data, arm, HOME_Q)
        set_arm_ctrl(model, data, arm, HOME_Q, GRIPPER_OPEN)
