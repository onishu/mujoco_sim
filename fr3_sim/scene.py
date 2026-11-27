"""FR3 単腕に Robotiq 2F-85 と3台のカメラを載せたシーンを組む。

座標系はロボットベース（取り付け面）原点。
+X が作業台の奥、+Y がロボットから見て左、+Z が上。
"""

from __future__ import annotations

import numpy as np
import mujoco

from fr3_sim.paths import FR3_XML, ROBOTIQ_XML, assets_ready

# 実機の RealSense に合わせた画角。解像度は学習時に縮小する前提で 640x480。
# 手首: RealSense D405（垂直画角 58 度）。FR3 Duo の参照構成が手首に使う型。
# 俯瞰: RealSense D435（垂直画角 42 度）をロボットの左右に1台ずつ。
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
WRIST_FOVY_DEG = 58.0
OVERVIEW_FOVY_DEG = 42.0

CAMERA_NAMES = ("overview_left", "overview_right", "wrist")

# 俯瞰カメラはベースの左右、作業台と腕の両方が入る位置。
# 数値はベース座標系のメートル。視線の先は腕の作業域の中ほど。
OVERVIEW_TARGET = (0.45, 0.0, 0.28)
OVERVIEW_LEFT_POS = (0.05, 0.90, 1.05)
OVERVIEW_RIGHT_POS = (0.05, -0.90, 1.05)

# 手首カメラはグリッパ base 座標系。+Z が指先方向。
# ハウジング側面から、指先の pinch サイトを見る。
WRIST_POS = (0.045, 0.0, 0.04)
WRIST_TARGET = (0.0, 0.0, 0.145)

ARM_JOINTS = tuple(f"fr3v2_joint{i}" for i in range(1, 8))
ARM_ACTUATORS = ARM_JOINTS
GRIPPER_ACTUATOR = "robotiq_fingers_actuator"
PINCH_SITE = "robotiq_pinch"

# Menagerie の FR3 home。グリッパは別アクチュエータ。
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
# 作業台の上。pinch のおおよそ (0.61, 0, 0.29)。
PRE_Q = np.array([0.0, 0.15, 0.0, -1.85, 0.0, 2.05, -0.7853])
# マーカーの直前。pinch のおおよそ (0.60, 0, 0.10)。
LOW_Q = np.array([0.0, 0.35, 0.0, -2.1, 0.0, 2.5, -0.7853])

# Menagerie の 2F-85 は 0 が開き、255 が閉じ。
GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 200.0

# 動作確認用の目印。接触は持たない。
MARKER_POS = (0.595, 0.0, 0.02)

# pick and place。立方体は一辺 4 cm。指が面を挟める大きさ。作業台の上面は z=0。
# 置き位置は奥（+X）。真横だと、指を真下に向けたまま届きにくい。
CUBE_HALF = 0.02
PICK_XY = (0.50, 0.00)
PLACE_XY = (0.68, 0.00)
TABLE_TOP_Z = 0.0

# ベルトはロボット正面を +Y に流れる。腕は掴み位置の上で待ち、物体が来てから降りる。
BELT_SPEED = 0.025
BELT_START_Y = -0.20
BELT_HALF_WIDTH = 0.07
BELT_TICK_COUNT = 5

# ペグインホール。円柱は直径 4 cm、高さ 8 cm。4 cm の立方体と同じく指が挟める太さ。
# 穴は奥（+X）。角穴の上に漏斗を付け、置き位置のずれを案内する。
PEG_RADIUS = 0.02
PEG_HALF_HEIGHT = 0.04
HOLE_XY = (0.66, 0.00)
HOLE_INNER = 0.028
FUNNEL_MOUTH = 0.058


def look_xyaxes(pos, target, world_up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo カメラの xyaxes。カメラは自分の -Z 方向を見る。"""
    pos = np.asarray(pos, dtype=float)
    target = np.asarray(target, dtype=float)
    up = np.asarray(world_up, dtype=float)
    forward = target - pos
    norm = np.linalg.norm(forward)
    if norm < 1e-8:
        raise ValueError("カメラ位置と注視点が重なっています。")
    forward = forward / norm
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    cam_z = -forward
    cam_y = np.cross(cam_z, right)
    cam_y = cam_y / np.linalg.norm(cam_y)
    cam_x = np.cross(cam_y, cam_z)
    return np.concatenate([cam_x, cam_y])


def build_spec(*, pick_place: bool = False, conveyor: bool = False, assembly: bool = False) -> mujoco.MjSpec:
    if not assets_ready():
        raise FileNotFoundError(
            "Menagerie のモデルがありません。先に python scripts/fetch_assets.py を実行してください。"
        )

    arm = mujoco.MjSpec.from_file(str(FR3_XML))
    # 2F-85 は elliptic cone と impratio=10 を前提にしている。
    # attach は親の option を残すので、結合前にこちらへ写す。
    arm.option.impratio = 10
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm.option.timestep = 0.002

    gripper = mujoco.MjSpec.from_file(str(ROBOTIQ_XML))
    # fr3v2_link8 は link7 から +Z に 107mm のフランジ座標系。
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

    # 既定のヘッドライトはカメラ方向から白い腕を照らして白飛びする。
    # 定向光だけを使い、背景も白から外す。影は外装に粒状のノイズが出るので切る。
    headlight = arm.visual.headlight
    headlight.active = 0
    headlight.ambient[:] = [0.0, 0.0, 0.0]
    headlight.diffuse[:] = [0.0, 0.0, 0.0]
    headlight.specular[:] = [0.0, 0.0, 0.0]
    arm.visual.rgba.haze[:] = [0.40, 0.44, 0.48, 1.0]
    arm.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.55, 0.58, 0.62],
        rgb2=[0.25, 0.28, 0.32],
        width=512,
        height=3072,
    )

    world = arm.worldbody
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
    table = world.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.55, 0.0, -0.02],
        size=[0.40, 0.45, 0.02],
        rgba=[0.48, 0.36, 0.24, 1.0],
        contype=0,
        conaffinity=0,
    )
    if pick_place or conveyor or assembly:
        # ベースは作業台に載っているので、台との接触は切る。物体と指は台に触れてよい。
        table.contype = 1
        table.conaffinity = 1
        table.condim = 4
        table.friction = [1.0, 0.005, 0.0001]
        arm.add_exclude(bodyname1="world", bodyname2="fr3v2_link0")
        arm.add_exclude(bodyname1="world", bodyname2="fr3v2_link1")
    if assembly:
        _add_peg(world)
        _add_socket(world)
    elif pick_place or conveyor:
        start_y = BELT_START_Y if conveyor else PICK_XY[1]
        cube = world.add_body(name="cube", pos=[PICK_XY[0], start_y, CUBE_HALF + 0.01])
        cube.add_freejoint(name="cube_free")
        cube.add_geom(
            name="cube_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
            mass=0.08,
            rgba=[0.85, 0.2, 0.15, 1.0],
            condim=4,
            friction=[1.4, 0.02, 0.001],
        )
        world.add_geom(
            name="place_pad",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[PLACE_XY[0], PLACE_XY[1], 0.001],
            size=[0.045, 0.045, 0.001],
            rgba=[0.25, 0.45, 0.75, 1.0],
            contype=0,
            conaffinity=0,
        )
        if conveyor:
            world.add_geom(
                name="belt_lane",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[PICK_XY[0], 0.0, 0.002],
                size=[BELT_HALF_WIDTH, 0.36, 0.001],
                rgba=[0.22, 0.22, 0.24, 1.0],
                contype=0,
                conaffinity=0,
            )
            span = 0.72
            for index in range(BELT_TICK_COUNT):
                tick = world.add_body(
                    name=f"belt_tick_{index}",
                    pos=[PICK_XY[0], -0.30 + index * span / BELT_TICK_COUNT, 0.004],
                    mocap=True,
                )
                tick.add_geom(
                    name=f"belt_tick_geom_{index}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[BELT_HALF_WIDTH * 0.7, 0.008, 0.001],
                    rgba=[0.75, 0.75, 0.72, 1.0],
                    contype=0,
                    conaffinity=0,
                )
    else:
        world.add_geom(
            name="workspace_marker",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=list(MARKER_POS),
            size=[0.02, 0.02, 0.02],
            rgba=[0.85, 0.2, 0.15, 1.0],
            contype=0,
            conaffinity=0,
        )

    world.add_camera(
        name="overview_left",
        pos=list(OVERVIEW_LEFT_POS),
        xyaxes=look_xyaxes(OVERVIEW_LEFT_POS, OVERVIEW_TARGET).tolist(),
        fovy=OVERVIEW_FOVY_DEG,
        resolution=[IMAGE_WIDTH, IMAGE_HEIGHT],
    )
    world.add_camera(
        name="overview_right",
        pos=list(OVERVIEW_RIGHT_POS),
        xyaxes=look_xyaxes(OVERVIEW_RIGHT_POS, OVERVIEW_TARGET).tolist(),
        fovy=OVERVIEW_FOVY_DEG,
        resolution=[IMAGE_WIDTH, IMAGE_HEIGHT],
    )

    arm.visual.global_.offwidth = IMAGE_WIDTH
    arm.visual.global_.offheight = IMAGE_HEIGHT
    return arm


def build_model(
    *, pick_place: bool = False, conveyor: bool = False, assembly: bool = False
) -> mujoco.MjModel:
    return build_spec(pick_place=pick_place, conveyor=conveyor, assembly=assembly).compile()


def _add_peg(world) -> None:
    peg = world.add_body(name="peg", pos=[PICK_XY[0], PICK_XY[1], PEG_HALF_HEIGHT + 0.01])
    peg.add_freejoint(name="peg_free")
    peg.add_geom(
        name="peg_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[PEG_RADIUS, PEG_HALF_HEIGHT],
        mass=0.08,
        rgba=[0.85, 0.55, 0.15, 1.0],
        condim=6,
        friction=[1.3, 0.001, 0.3],
    )


def _add_socket(world) -> None:
    """角穴と、その上の板を傾けた漏斗。指は穴に入れず、ペグだけを落とす。"""
    hx, hy = HOLE_XY
    thickness = 0.006
    wall_height = 0.050
    inner = HOLE_INNER
    mouth = FUNNEL_MOUTH
    z0 = wall_height - 0.004
    z1 = 0.078
    _socket_wall(world, "hole_px", [hx + inner + thickness, hy, wall_height / 2], [thickness, inner + thickness * 2, wall_height / 2])
    _socket_wall(world, "hole_nx", [hx - inner - thickness, hy, wall_height / 2], [thickness, inner + thickness * 2, wall_height / 2])
    _socket_wall(world, "hole_py", [hx, hy + inner + thickness, wall_height / 2], [inner, thickness, wall_height / 2])
    _socket_wall(world, "hole_ny", [hx, hy - inner - thickness, wall_height / 2], [inner, thickness, wall_height / 2])
    run = mouth - inner
    rise = z1 - z0
    slope = float(np.hypot(run, rise))
    mid_z = (z0 + z1) / 2
    _funnel_plate(world, "funnel_px", [hx + (inner + mouth) / 2, hy, mid_z], slope, mouth * 2, (run, 0.0, rise), (-rise, 0.0, run))
    _funnel_plate(world, "funnel_nx", [hx - (inner + mouth) / 2, hy, mid_z], slope, mouth * 2, (-run, 0.0, rise), (rise, 0.0, run))
    _funnel_plate(world, "funnel_py", [hx, hy + (inner + mouth) / 2, mid_z], slope, mouth * 2, (0.0, run, rise), (0.0, -rise, run))
    _funnel_plate(world, "funnel_ny", [hx, hy - (inner + mouth) / 2, mid_z], slope, mouth * 2, (0.0, -run, rise), (0.0, rise, run))


def _socket_wall(world, name: str, pos: list[float], size: list[float]) -> None:
    world.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        rgba=[0.25, 0.27, 0.30, 1.0],
        condim=6,
        friction=[0.25, 0.001, 0.02],
    )


def _funnel_plate(
    world,
    name: str,
    pos: list[float],
    slope: float,
    span: float,
    along: tuple[float, float, float],
    normal: tuple[float, float, float],
) -> None:
    # 薄い方向を法線、長い方向を斜面に合わせる。法線は穴の内側かつ上を向く。
    world.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=[slope / 2, span / 2, 0.003],
        quat=_quat_xz(along, normal).tolist(),
        rgba=[0.35, 0.38, 0.42, 1.0],
        condim=6,
        friction=[0.25, 0.001, 0.02],
    )


def _quat_xz(x_direction: tuple[float, float, float], z_direction: tuple[float, float, float]) -> np.ndarray:
    """ローカル +X を斜面方向、ローカル +Z を法線に向ける。"""
    z_axis = np.asarray(z_direction, dtype=float)
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.asarray(x_direction, dtype=float)
    x_axis = x_axis - z_axis * float(np.dot(x_axis, z_axis))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rotation = np.column_stack([x_axis, y_axis, z_axis])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    return quat


def apply_arm_qpos(model: mujoco.MjModel, data: mujoco.MjData, q: np.ndarray) -> None:
    for name, value in zip(ARM_JOINTS, q, strict=True):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint_id]] = value


def set_ctrl(model: mujoco.MjModel, data: mujoco.MjData, q: np.ndarray, gripper: float) -> None:
    for name, value in zip(ARM_ACTUATORS, q, strict=True):
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.ctrl[actuator_id] = value
    gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR)
    data.ctrl[gripper_id] = gripper
