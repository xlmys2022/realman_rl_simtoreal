"""三物块插入。规控和残差 PPO 仅使用可观测信号，成败由每个物理步判定。"""

from collections import deque
from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import DEFAULT_CALIBRATION, INSERTION_SCENE, REALMAN_TABLETOP, file_sha256, settings
from .control import (
    CartesianController,
    SIGNS,
    ToolKinematics,
    angle_to_width,
    rotation_matrix,
    rotation_vector,
    transform,
    validate_transform,
    width_to_angle,
)
from .simulation import (
    Gripper,
    MujocoRgbdCamera,
    OPTICAL_TO_MUJOCO,
    PAD_PENETRATION,
    SUPPORT_PENETRATION,
    UNEXPECTED_PENETRATION,
    initialize,
    load_model,
    require,
)
from .vision import UprightCubeDetector, cube_outline_yaw, load_calibration, orange_mask

CENTER = (0.35, 0.0)
TABLE = 0.75
AREA_HALF = (0.065, 0.030)
BOUNDARY_RESERVE = 0.0005
MAX_PUSH = 0.010
INSERTION_VERSION = 'insertion_v5'
BLOCK = (0.044, 0.044, 0.041)
PEG = (0.0205, 0.044, 0.075)
DENSITY = 1140.0  # 实心尼龙名义值，未称重
SPACING = 0.070
TIP_OFFSET = 0.030727  # 同一桌面持块、闭爪触底的 TCP Z 差，沿工具 +Z
START_HEIGHT = BLOCK[2] + 0.010
BOTTOM_TARGET = 0.001  # 目标预留 1 mm，不主动压桌
BOTTOM_BAND = 0.002  # 整个底面须进入最后 2 mm
DOWN = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))


@dataclass(frozen=True)
class InsertionGeometry:
    """仿真使用世界系默认值。真机使用桌面原点为零的 Task 系。"""
    center: tuple = CENTER
    table: float = TABLE
    edge: float = BLOCK[0]
    peg: tuple = PEG
    tip_tcp: tuple = (0., 0., TIP_OFFSET)
    height: float = BLOCK[2]

    @property
    def side_half(self):
        return np.array([self.edge, self.edge, self.height]) / 2


@dataclass(frozen=True)
class ContactSettings:
    lateral_n: float = 0.30
    onset_n: float = 0.35
    edge_n: float = 0.8
    trim_n: float = 1.0
    stuck_n: float = 1.2
    relief_n: float = 1.8
    magnitude_only: bool = False
    moment_arm_m: float | None = REALMAN_TABLETOP.flange_tcp_m + TIP_OFFSET
    period_s: float = 0.05
    push_step_m: float = 0.00045
    axial_step_m: float = 0.002
    boundary_reserve_m: float = BOUNDARY_RESERVE
    max_push_m: float = MAX_PUSH
    light_push_n: float = 0.05


@dataclass(frozen=True)
class TaskFrame:
    """T_base_task 在首次观测结束时冻结，槽口估计更新不会改变外框。"""
    base_from_task: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, 'base_from_task', validate_transform(self.base_from_task, 'T_base_task'))

    @property
    def axes(self):
        return self.base_from_task[:3, :3]

    @property
    def origin(self):
        return self.base_from_task[:3, 3]

    def to_base(self, position, rotation):
        return self.origin + self.axes @ position, self.axes @ rotation

    def to_task(self, position, rotation):
        return self.axes.T @ (position - self.origin), self.axes.T @ rotation

    @classmethod
    def from_sides(cls, centers, yaw, table_z):
        # 左右由颜色区分。用中心连线消除正方形边向的 π/2 歧义，保留两块相对错位。
        dx, dy = centers[1, :2] - centers[0, :2]
        heading = np.arctan2(dy, dx)
        residual = (yaw - heading + np.pi / 4) % (np.pi / 2) - np.pi / 4
        if np.hypot(dx, dy) < 1e-6 or np.max(np.abs(residual)) >= np.deg2rad(40):
            raise ValueError('两侧块方向不明确')
        angle = heading + residual.mean()
        origin = np.r_[centers[:, :2].mean(axis=0), table_z]
        frame = cls(transform(origin, rotation_matrix([0., 0., angle])))
        rotations = np.stack([rotation_matrix([0., 0., a]) for a in residual - residual.mean()])
        return frame, (centers - origin) @ frame.axes, rotations


@dataclass(frozen=True)
class InsertionConfig:
    physics_timestep: float
    control_period: float
    tcp_request_speed_limit_m_s: float
    joint_step: float
    cartesian_smoothing: float
    max_reference_lag: float
    max_rotation_lag: float
    workspace_low: tuple
    workspace_high: tuple
    hold_seconds: float
    max_steps: int
    uncertainty: int
    observation_mode: str
    history_steps: int

    def __post_init__(self):
        if (
            self.observation_mode not in ('initial_only', 'wrist_hsv')
            or not isinstance(self.history_steps, int)
            or self.history_steps < 4
        ):
            raise ValueError('Invalid insertion observation settings')
        if self.uncertainty not in range(5):
            raise ValueError('Unknown uncertainty level')
        if self.max_steps < 1 or not self.hold_seconds >= self.physics_timestep > 0:
            raise ValueError('Invalid insertion duration')


# 观察位和接触阶段起点均与物块布局无关。插入块在原起点遮住左侧顶面。
OBSERVATION_TCP = (0.306, -0.039, 0.876)
INSERTION_TCP = (*CENTER, TABLE + TIP_OFFSET + START_HEIGHT)


class InsertionContacts:
    """允许物块互推、桌面支撑和指垫夹持。夹指直接推侧块属于非法接触。"""

    def __init__(self, model):
        self.target, left, right, table = [
            model.geom(s).id for s in ('target_box', 'left_box', 'right_box', 'support_top')
        ]
        self.kinds = np.zeros((model.ngeom, model.ngeom), dtype=np.uint8)
        seat = model.geom('4C2_baselink_collision').id
        self.kinds[seat, self.target] = self.kinds[self.target, seat] = 5
        self.peg_half = model.geom_size[self.target]
        for i in range(model.ngeom):
            for k, name in enumerate(('left_pad_', 'right_pad_'), 1):
                if model.geom(i).name.startswith(name):
                    self.kinds[i, self.target] = self.kinds[self.target, i] = k
        for i in (self.target, left, right):
            self.kinds[i, table] = self.kinds[table, i] = 3
        for i, j in ((self.target, left), (self.target, right), (left, right)):
            self.kinds[i, j] = self.kinds[j, i] = 4
        self.limits = np.array(
            [UNEXPECTED_PENETRATION, PAD_PENETRATION, PAD_PENETRATION, SUPPORT_PENETRATION, 0.0003, 0.0003]
        )

    def types(self, data):
        pairs = data.contact.geom
        kinds = self.kinds[pairs[:, 0], pairs[:, 1]]
        # 仅允许绿色块顶面沿法向浅抵靠基体。保留真实接触求解与其他碰撞检测。
        for i in np.flatnonzero(kinds == 5):
            c = data.contact[i]
            axes = data.geom_xmat[self.target].reshape(3, 3)
            point = (c.pos - data.geom_xpos[self.target]) @ axes
            outward = c.frame[:3] if c.geom[0] == self.target else -c.frame[:3]
            if (c.dist < -self.limits[5] or outward @ axes[:, 2] < 0.995
                    or abs(point[2] - self.peg_half[2]) > self.limits[5]
                    or np.any(abs(point[:2]) > self.peg_half[:2] + self.limits[5])):
                kinds[i] = 0
        return kinds

    def check(self, data):
        require(
            np.all(data.contact.dist >= -self.limits[self.types(data)]),
            'Unexpected collision or excessive penetration',
        )

    def grip(self, model, data):
        # 双指真实接触压力只用于夹持验收，不进入策略。
        result = np.zeros(2)
        force = np.empty(6)
        for i, kind in enumerate(self.types(data)):
            if kind in (1, 2):
                mujoco.mj_contactForce(model, data, i, force)
                result[kind - 1] += force[0]
        return result


def apply_dynamics(model, data, conditions):
    # 实心矩形尼龙块，绕质心的三个主惯量分别计算。
    squared = np.square(BLOCK)
    pairs = {
        frozenset((model.geom(i).name, model.geom(j).name)): k
        for k, (i, j) in enumerate(zip(model.pair_geom1, model.pair_geom2))
    }
    for i, name in enumerate(('left', 'right')):
        body = model.body(name + '_object').id
        mass = conditions.masses[i]
        model.body_mass[body] = mass
        model.body_inertia[body] = mass * (squared.sum() - squared) / 12
        for other, mu in [('target_box', conditions.peg_mu[i]), ('support_top', conditions.floor_mu[i])]:
            model.pair_friction[pairs[frozenset((name + '_box', other))], :2] = mu
    mujoco.mj_setConst(model, data)


def place_peg(data, grip, tcp, tip_offset):
    """仅复位时沿指垫切面移动、绕闭合轴旋转，不向指垫法向引入穿透。"""
    x, z, pitch = grip
    # 倾斜预夹持时以最高的顶边抵靠基体，禁止复位时穿入基体。
    rel_z = PEG[2] / 2 - tip_offset
    z = min(z, (PEG[2] - tip_offset) * (1 - np.cos(pitch)) - PEG[0] / 2 * abs(np.sin(pitch)))
    pose = data.joint('target_free').qpos
    pose[:3] = tcp + np.array([x + rel_z * np.sin(pitch), 0.0, z + rel_z * np.cos(pitch)])
    pose[3:] = [np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]


def wrist_scene(scene):
    """只添加光学坐标系，不添加相机质量、几何体或关节。"""
    spec = scene if isinstance(scene, mujoco.MjSpec) else mujoco.MjSpec.from_file(str(scene))
    cfg = REALMAN_TABLETOP
    calibration = load_calibration(DEFAULT_CALIBRATION)
    require(calibration.camera_serial == cfg.camera_serial, 'Unexpected wrist camera')
    pose = calibration.camera_to_flange()
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, (pose[:3, :3] @ OPTICAL_TO_MUJOCO).ravel())
    w, h = cfg.camera_width, cfg.camera_height
    spec.body('link_6').add_camera(
        name='wrist_rgb',
        pos=pose[:3, 3],
        quat=quat,
        resolution=[w, h],
        sensor_size=[0.0064, 0.0048],
        focal_pixel=[cfg.camera_fx_px, cfg.camera_fy_px],
        principal_pixel=[(w - 1) / 2 - cfg.camera_cx_px, (h - 1) / 2 - cfg.camera_cy_px],
    )
    return spec


class InsertionRuntime:
    def __init__(self, config, start, down):
        self.config = config
        self.model, self.joint_ids, self.actuator_ids = load_model(wrist_scene(INSERTION_SCENE), gravity_compensation=True)
        self.camera = MujocoRgbdCamera(self, depth_unit_m=REALMAN_TABLETOP.depth_unit_m)
        model = self.model
        # IK 和参考预检使用独立的名义模型，不能访问每回合的质量、摩擦或物体真值。
        self.nominal = copy(model)
        self.start = np.array(start)
        self.kinematics = ToolKinematics(self.nominal, 'grasp_site')
        self.policy = InsertionContacts(model)
        self._probe = mujoco.MjData(self.nominal)
        self._prepared = False
        self.data = initialize(model)
        self.gripper = Gripper(model, self.data, contact_policy=self.policy)
        self.width = angle_to_width(0.1)
        self.dt = model.opt.timestep
        self.steps = round(config.control_period / self.dt)
        require(
            np.isclose(self.dt, config.physics_timestep)
            and self.steps > 0
            and np.isclose(self.steps * self.dt, config.control_period),
            'Invalid simulation clock',
        )
        # 从场景名称查找索引，三自由关节的顺序与批量几何检查一致。
        self.objects = [model.joint(name + '_free') for name in ('target', 'left', 'right')]
        require(
            [j.qposadr[0] for j in self.objects] == [12, 19, 26]
            and [j.dofadr[0] for j in self.objects] == [12, 18, 24]
            and np.array_equal(self.actuator_ids, np.arange(6))
            and np.array_equal(self.kinematics.qadr, np.arange(6))
            and (model.nq, model.nv, model.nu, model.nsensordata) == (33, 30, 7, 6),
            'Unexpected joint, actuator or sensor layout',
        )
        ik = self.kinematics.solve_ik(
            np.array(start),
            np.deg2rad([0, 6, 89, 0, 85, -180]),
            np.array(down),
            position_tolerance=1e-9,
            seed_weight=1e-7,
        )
        require(ik.success, 'Unreachable pregrasp')
        self.home = ik.q

    def prepare(self, sides, *, conditions, tip_offset=TIP_OFFSET):
        self._prepared = False
        d, model = self.data, self.model
        apply_dynamics(model, d, conditions)
        mujoco.mj_resetDataKeyframe(model, d, model.key('home').id)
        d.qpos[:6] = d.ctrl[:6] = self.home
        # 初始每个指垫约 10 µm 预压，防止浮点误差导致单侧首先承载。
        for name, sign in SIGNS.items():
            d.joint(name).qpos[:] = sign * width_to_angle(PEG[1] - 0.00002)
        d.ctrl[-1] = width_to_angle(self.width)
        grip = conditions.grip_x_z_pitch
        place_peg(d, grip, self.start, tip_offset)
        mujoco.mj_forward(model, d)
        self.integrate(self.home, round(0.35 / self.dt))
        require(not self.failure, f'Pregrasp failed: {self.failure}')
        for joint, (x, y, yaw) in zip(self.objects[1:], sides, strict=True):
            pose = d.joint(joint.name).qpos
            pose[:2] = x, y
            pose[3:] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            pose[2] = model.qpos0[joint.qposadr[0] + 2]
        d.qvel[18:] = 0.0
        d.time = 0.0
        d.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(model, d)
        self.integrate(self.home, round(0.05 / self.dt))
        require(
            not self.failure and min(self.policy.grip(model, d)) > 0.1 and np.linalg.norm(d.qvel[12:15]) < 0.001,
            'Unstable reset',
        )
        self.tare = self.wrench.copy()
        self._prepared = True

    def get_joint_state(self):
        return dict(
            position_rad=self.data.qpos[:6].copy(),
            velocity_rad_s=self.data.qvel[:6].copy(),
            reference_rad=self.data.ctrl[:6].copy(),
        )

    def tcp_pose(self):
        site = self.kinematics.site_id
        return self.data.site_xpos[site].copy(), self.data.site_xmat[site].reshape(3, 3).copy()

    def update_probe(self, sensors, nominal_center_offset):
        """只把可观测位姿写入静态探针。指爪按测量开口和连杆几何重建。"""
        probe = self._probe
        self._center_offset = nominal_center_offset
        angle = width_to_angle(sensors.width)
        for name, sign in SIGNS.items():
            probe.joint(name).qpos[:] = sign * angle
        for i, name in enumerate(('left_free', 'right_free')):
            pose = probe.joint(name).qpos
            pose[:3] = sensors.centers[i]
            mujoco.mju_mat2Quat(pose[3:], sensors.rotations[i].ravel())

    def reference_is_safe(self, target):
        probe = self._probe
        probe.qpos[:6] = target
        # 待检位姿的夹持块只用名义变换。真实接触只能在推进后终止回合。
        pos, tool = self.kinematics.fk(target)
        probe.qpos[12:15] = pos + tool[:, 2] * self._center_offset
        mujoco.mju_mat2Quat(probe.qpos[15:19], (tool @ np.diag([1.0, -1.0, -1.0])).ravel())
        mujoco.mj_fwdPosition(self.nominal, probe)
        if (self.policy.types(probe) == 0).any():
            return False, 'robot_collision'
        return True, None

    def advance(self, target, width, observer=None):
        require(abs(width - self.width) < 1e-9, 'Insertion keeps the gripper preloaded')
        require(
            np.max(abs(target - self.data.ctrl[:6])) <= self.config.joint_step + 1e-9,
            'Joint command exceeds rate limit',
        )
        self.integrate(target, self.steps)
        if observer:
            observer(self)

    def integrate(self, target, steps):
        """复用关节插值规律。记录所有物理步以捕获两个控制周期之间的越界和掉块。"""
        d, model = self.data, self.model
        alpha = np.arange(1, steps + 1)[:, None] / steps
        commands = d.ctrl[:6] + (target - d.ctrl[:6]) * alpha**2 * (3 - 2 * alpha)
        # 六轴、六个夹爪铰链、三个自由关节。夹爪命令全程恒定，物块只由 mj_step 推进。
        history = np.empty((steps, model.nq + model.nv + model.nsensordata + 2))
        q, v, wrench, pads = np.split(history, [model.nq, model.nq + model.nv, history.shape[1] - 2], axis=1)
        self.failure = None
        self.penetration = 0.0
        self.pushed = False
        start = d.time
        for i, cmd in enumerate(commands):
            d.ctrl[:6] = cmd
            mujoco.mj_step(model, d)
            q[i], v[i], wrench[i] = d.qpos, d.qvel, d.sensordata
            kinds = self.policy.types(d)
            counts = np.bincount(kinds, minlength=5)
            pads[i] = counts[1:3]
            self.pushed |= bool(counts[4])
            if counts[0]:
                self.failure = 'robot_collision'
            depth = -d.contact.dist.min(initial=0.0)
            self.penetration = max(self.penetration, depth)
            if depth > 0.0002 and np.any(d.contact.dist < -self.policy.limits[kinds]):
                self.failure = 'penetration'
        mujoco.mj_forward(model, d)
        self.poses = q[:, 12:].reshape(steps, 3, 7)
        self.velocities = v[:, 12:].reshape(steps, 3, 6)
        self.gripped = (pads > 0).all(axis=1)
        self.wrench = wrench[-10:].mean(axis=0)
        self.peak_speed = np.abs(v[:, 6:12]).max()
        self.mimic = np.abs(q[:, self.gripper.qadr] - q[:, 6:7] * self.gripper.signs).max()
        if (
            not np.isfinite(history).all()
            or abs(d.time - start - steps * self.dt) > 1e-8
            or any(w.number for w in d.warning)
        ):
            raise RuntimeError('MuJoCo numerical failure')
        if self.mimic > 0.001 or self.peak_speed > 1.001 or abs(v[:, :6]).max() > np.pi / 6:
            self.failure = 'joint_limits'
        if not self.failure:
            self.gripper._check_state()


LEVELS = ((0, 0, 0), (1, 1, 2), (2, 2, 5), (3, 2, 7), (4, 3, 9), (6, 3, 12))


def sample_sides(rng, level):
    dx, dy, degrees = LEVELS[level]
    poses = np.empty((2, 3))
    for i, sign in enumerate((-1, 1)):
        while True:
            x, y, yaw = rng.uniform(-1.0, 1.0, 3) * (dx * 0.001, dy * 0.001, np.deg2rad(degrees))
            x += sign * SPACING / 2
            extent = BLOCK[0] / 2 * (abs(np.cos(yaw)) + abs(np.sin(yaw)))
            if min(AREA_HALF[0] - abs(x), AREA_HALF[1] - abs(y)) - extent >= BOUNDARY_RESERVE:
                poses[i] = CENTER[0] + x, CENTER[1] + y, yaw
                break
    return poses


def matrices(quat):
    """向量化地处理每个物理步，包含可能倾倒的侧块。"""
    w, x, y, z = np.moveaxis(quat, -1, 0)
    entries = (
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    )
    return np.stack(entries, axis=-1).reshape(quat.shape[:-1] + (3, 3))


def side_margins(positions, rotations, geometry=InsertionGeometry()):
    # 盒子在各轴的投影半径等于三个半边的绝对投影之和，等价于检查全部八个顶点。
    radii = np.abs(rotations[..., :2, :]) @ geometry.side_half
    return (AREA_HALF - np.abs(positions[..., :2] - geometry.center) - radii).min(axis=-1)


def boundary_margin(positions, rotations, geometry=InsertionGeometry()):
    return side_margins(positions, rotations, geometry).min(axis=-1)


def slot(centers, rotations, edge=BLOCK[0], *, height=None):
    """沿两侧内表面法向的角平分线估计通道。仅依赖可替换的物块位姿。"""
    yaw = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    angle = yaw.mean()
    axis = np.array([np.cos(angle), np.sin(angle), 0.0])
    half = np.abs(axis @ rotations) @ (np.array([edge, edge, edge if height is None else height]) / 2)
    gap = (centers[1] - centers[0]) @ axis - half.sum()
    center = centers.mean(axis=0) + axis * ((half[0] - half[1]) * 0.5)
    return center, axis, gap, yaw


def bottom_clearances(height, rotation, peg):
    """输入底面中心相对桌面的高度，返回倾斜底面四角的最低、最高净空。"""
    extent = np.abs(rotation[..., 2, :2]) @ (np.asarray(peg[:2]) / 2)
    return height - extent, height + extent


def physical_status(poses, velocities, gripped):
    """独立于 TCP 和奖励，按真实盒体位置验收。顶在侧块上、歪插或绕到外面都不能成功。"""
    positions = poses[..., :3]
    rotation = matrices(poses[..., 3:])
    margin = boundary_margin(positions[:, 1:], rotation[:, 1:])
    peg = rotation[:, 0]
    bottom = positions[:, 0] - peg[:, :, 2] * (PEG[2] / 2)
    lowest, highest = bottom_clearances(bottom[:, 2] - TABLE, peg, PEG)
    # 在插入块自身坐标中，两侧中心须在相反方向，且两侧均有充分的竖向和横向重叠。
    relative = (positions[:, 1:] - bottom[:, None, :]) @ peg
    minimum = BLOCK[0] / 2 + PEG[0] / 4
    between = (relative[:, 0, 0] < -minimum) & (relative[:, 1, 0] > minimum)
    overlap = (np.abs(relative[:, :, 1]) < PEG[1] / 4).all(axis=1) & (
        np.abs(positions[:, 1:, 2] - TABLE - BLOCK[2] / 2) < 0.003
    ).all(axis=1)
    stable = (np.linalg.norm(velocities[..., :3], axis=-1).max(axis=1) < 0.003) & (
        np.linalg.norm(velocities[..., 3:], axis=-1).max(axis=1) < 0.12
    )
    good = (
        between
        & overlap
        & gripped
        & stable
        & (peg[:, 2, 2] >= np.cos(np.deg2rad(5.0)))
        & (highest <= BOTTOM_BAND)
        & (lowest >= -SUPPORT_PENETRATION)
    )
    return margin, good, BLOCK[2] - highest[-1]


@dataclass(frozen=True)
class Conditions:
    # 分别按左、右排列。长度 m、角度 rad、质量 kg。
    masses: tuple = (float(np.prod(BLOCK) * DENSITY),) * 2
    floor_mu: tuple = (0.38, 0.38)
    peg_mu: tuple = (0.28, 0.28)
    grip_x_z_pitch: tuple = (0.0, 0.0, 0.0)
    bias_xy_yaw: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    def measure(self, centers, rotations):
        """只对每次新视觉测量施加一次回合固定偏差，不在历史估计上重复叠加。"""
        for i, (x, y, yaw) in enumerate(self.bias_xy_yaw):
            centers[i, :2] += (x, y)
            rotations[i] = rotation_matrix(np.array([0.0, 0.0, yaw])) @ rotations[i]
            # 限制位姿分辨率，避免从微米级桌面压陷反推隐藏质量。
            centers[i] = np.round(centers[i], 4)
            vector = rotation_vector(rotations[i], np.eye(3))
            rotations[i] = rotation_matrix(np.deg2rad(np.round(np.rad2deg(vector), 1)))
        return centers, rotations


def sample_conditions(rng, difficulty):
    if difficulty not in range(5):
        raise ValueError('Invalid uncertainty')
    if not difficulty:
        return Conditions()
    masses = tuple(np.prod(BLOCK) * DENSITY * rng.uniform(0.95, 1.05, 2))
    floor = tuple(rng.uniform(0.20, 0.56, 2))
    peg = tuple(rng.uniform(0.18, 0.40, 2))
    grip = (0.0, 0.0, 0.0)
    bias = np.zeros((2, 3))
    if difficulty >= 2:
        grip = tuple(rng.uniform(-1.0, 1.0, 3) * [0.00045, 0., np.deg2rad(0.35)])
    if difficulty >= 3:
        # 公共标定偏差和两块各自的定位偏差分开采样，不随控制步刷新。
        bias += rng.uniform(-1.0, 1.0, 3) * [0.00065, 0.00065, np.deg2rad(0.5)]
        bias += rng.uniform(-1.0, 1.0, (2, 3)) * [0.00025, 0.00025, np.deg2rad(0.4)]
    if difficulty >= 4:
        bias += rng.uniform(-1.0, 1.0, (2, 3)) * [0.00025, 0.00025, np.deg2rad(0.4)]
    return Conditions(masses, floor, peg, grip, tuple(map(tuple, bias)))


SIDE_HSV = (((18, 62, 112), (34, 255, 255)), ((99, 150, 108), (120, 255, 255)))


def locate_sides(frame, edge, top_z, ranges=SIDE_HSV, *, outline=False, height=None, diagnostics=None,
                 local_table=False):
    """缺测的侧块单独返回 None。可按颜色顺序收集原始 HSV 掩膜和筛选结果。"""
    result = []
    if local_table:
        masks = [orange_mask(frame.rgb, low, high) for low, high in ranges]
        exclude = np.bitwise_or.reduce(masks)
    for index, (low, high) in enumerate(ranges):
        detector = UprightCubeDetector(edge_m=edge, hsv_low=low, hsv_high=high, minimum_pixels=100)
        if local_table:
            found = detector.detect_side(frame, masks[index], exclude, top_z, height)
        else:
            found = detector.detect(frame, top_z_bounds_m=(top_z - 0.004, top_z + 0.004), height_m=height)
        stats = detector.diagnostics
        if diagnostics is not None:
            diagnostics.append((detector.hsv_mask, stats))
        # 只信任有充分顶面支持的观测。正方形边向有 90 度等价解。
        if found is None:
            result.append(None)
            continue
        if not local_table and found.pixels < 500:
            stats.update(reason='顶面像素不足', detail=f'{found.pixels}/500 px')
            result.append(None)
            continue
        if not local_table and found.confidence < 0.97:
            stats.update(reason='顶面置信度不足', detail=f'{found.confidence:.3f}/0.97')
            result.append(None)
            continue
        yaw = (found.yaw_rad + np.pi / 4) % (np.pi / 2) - np.pi / 4
        if outline and height is None:
            # 斜视时侧面也会落在 HSV 轮廓内，此时保留 RGB-D 顶面方向。
            angle = cube_outline_yaw(frame, detector.mask, found.position_m[2] + edge / 2, edge)
            if angle is not None and abs((angle - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4) < np.deg2rad(3):
                yaw = angle
        if diagnostics is not None:
            stats.update(center_m=found.position_m.tolist(), yaw_deg=float(np.rad2deg(yaw)))
        result.append((found.position_m, yaw, found.confidence))
    return result


class SlotEstimate:
    @classmethod
    def stationary(cls, centers, rotations, edge, confidence, stamp, *, height=None):
        estimate = cls.__new__(cls)
        estimate.centers, estimate.rotations = centers.copy(), rotations.copy()
        estimate.initial = centers.copy()
        estimate.initial_gap = slot(centers, rotations, edge, height=height)[2]
        estimate.visible = np.zeros(2, bool)
        estimate.last_seen = np.full(2, stamp)
        estimate.confidence = np.array(confidence, dtype=float)
        estimate.captures = 1
        return estimate

    def __init__(self, frame, base, measure):
        self.centers = np.empty((2, 3))
        self.rotations = np.empty((2, 3, 3))
        self.visible = np.zeros(2, bool)
        self.last_seen = np.zeros(2)
        self.confidence = np.zeros(2)
        self.captures = 0
        self.observe(frame, base, measure)
        if not self.visible.all():
            raise ValueError('Both side blocks must be visible at the observation pose')
        self.initial = self.centers.copy()
        self.initial_gap = slot(self.centers, self.rotations, height=BLOCK[2])[2]

    def observe(self, frame, base, measure):
        origin, axes = base
        self.captures += 1
        self.visible[:] = False
        detections = locate_sides(frame, BLOCK[0], TABLE + BLOCK[2] - origin[2], height=BLOCK[2])
        centers = np.zeros((2, 3))
        rotations = np.stack([np.eye(3)] * 2)
        for i, found in enumerate(detections):
            if found is None:
                continue
            pos, yaw, score = found
            centers[i] = origin + axes @ pos
            rotations[i] = axes @ rotation_matrix(np.array([0.0, 0.0, yaw]))
            self.last_seen[i] = frame.timestamp
            self.visible[i] = True
            self.confidence[i] = score
        measure(centers, rotations)
        self.centers[self.visible] = centers[self.visible]
        self.rotations[self.visible] = rotations[self.visible]

    def propagate(self, before, current, guide):
        """只累计实测外移与已越过内壁的行程交集。弱信号需连续、同号。"""
        self.visible[:] = False
        window = guide.push_window
        guide.push_mean_n = None
        sign = guide.direction
        i = int(sign > 0)
        axis = before.axis
        dx = sign * ((current.tip - before.tip) @ axis)
        travel = current.contact_travel(sign)
        if not guide.push or guide.retract or dx <= 0 or travel <= 0:
            window.clear()
            return 0.
        # 合力保护和触底判据不使用轻载阈值。受力符号尚未标定，只检查短窗内一致性。
        force = current.push_force
        if window and window[-1][0] * force <= 0:
            window.clear()
        if abs(force) >= guide.settings.lateral_n:
            window.clear()
        else:
            window.append((force, dx))
            if len(window) < window.maxlen:
                return 0.
            loads, steps = np.array(window).T
            threshold = guide.settings.light_push_n
            guide.push_mean_n = float(loads.mean())
            if abs(guide.push_mean_n) < threshold or min(abs(loads)) < threshold / 2:
                return 0.
            dx = steps.sum()
            # 确认后逐帧滑动，保留力证据。已计入的行程不能再次累计。
            window.clear()
            window.extend((f, 0.) for f in loads[1:])
        motion = min(travel, dx)
        self.centers[i] += sign * axis * motion
        self.confidence[i] *= np.exp(-motion / 0.006)
        return float(motion)


class ContactGuide:
    """仅使用本体、腕力与估计的物块几何。每个控制周期更新一次。"""

    def margins(self, s):
        return side_margins(s.possible_centers(self), s.rotations, s.geometry)

    @classmethod
    def start(cls, s, settings=ContactSettings()):
        radii = np.abs(s.rotations[:, :2]) @ s.geometry.side_half
        travel = max(0.0, 0.0215 - s.guide_gap)
        end = s.centers[:, :2] - s.geometry.center + np.outer([-travel, travel], s.axis[:2])
        aligned_radius = s.geometry.edge / 2 * np.abs(s.axis).sum()
        projected = AREA_HALF - np.abs(end) - np.maximum(radii, aligned_radius) - settings.boundary_reserve_m
        margins = side_margins(s.centers, s.rotations, s.geometry) - settings.boundary_reserve_m
        return cls(projected, margins, radii[:, 1] - aligned_radius, settings)

    def __init__(self, projected, margins, yaw_relief, settings):
        self.settings = settings
        self.push_window = deque(maxlen=round(0.3 / settings.period_s))
        self.push_mean_n = None
        # 优先拨向剩余空间大的侧块，兼顾旋转时短边越界的风险。
        score = projected.min(axis=1) + 0.15 * projected[:, 0] + 0.5 * margins
        self.direction = 1 if score[1] >= score[0] else -1
        # 两块都贴近边界时，优先让偏航较大的块旋向通道方向以减小横向包络。
        # 若长边方向不足以容纳预计行程，则沿用原剩余空间评分。
        side = int(np.argmax(yaw_relief))
        if (
            margins.max() < 0.0011
            and margins[side] > 0
            and projected[side, 0] > 0
            and margins[side] + yaw_relief[side] > margins.max()
        ):
            self.direction = 2 * side - 1
        self.last_gap = None
        self.push = False
        self.opened = False
        self.trim = 0.0
        self.moment = 0.0
        self.best_gap = 0.0
        self.stalled = 0
        self.retry = False
        self.retract = False
        self.blocked_steps = 0
        self.stuck_steps = 0
        self.edge_loads = 0
        self.last_height = None

    def status(self):
        return dict(direction=int(self.direction), push=bool(self.push), retry=bool(self.retry),
                    retract=bool(self.retract), stalled=float(self.stalled), stuck_steps=float(self.stuck_steps))

    def update(self, s, margins):
        c = self.settings
        ticks = c.period_s / 0.05
        # 推拨判据按可执行的横向步长折算，低速时需先走完进入侧壁前的空行程。
        travel_ticks = c.push_step_m / 0.00045
        h = s.guide_height
        load = abs(s.wrench[2]) if c.magnitude_only else s.wrench[2]
        # 推拨位移只是估计。回正后以低速试插的轴向载荷与实际下降量复核。
        blocked = (
            self.opened
            and 0.038 < h < 0.0415
            and load > c.edge_n
            and self.last_height is not None
            and self.last_height - h < 0.0001 * ticks
        )
        self.last_height = h
        self.blocked_steps = self.blocked_steps + ticks if blocked else max(0, self.blocked_steps - ticks)
        i = int(self.direction > 0)
        # 本帧已计入侧块的位移也属于接触行程，更新估计后剩余行程可能为零。
        contact = self.push and not self.retract and (s.push_delta > 0 or s.contact_travel(self.direction) > 0)
        if s.gap > self.best_gap + 0.0002:
            self.best_gap = s.gap
            self.stalled = 0
        elif contact:
            self.stalled += travel_ticks
        else:
            self.stalled = 0
        # 较大的横向阻力却没有相应的开口增长，继续硬推易引起指间滑移。
        if self.last_gap is None:
            self.initial_gap = self.last_gap = s.gap
        stuck = (s.gap - self.initial_gap > 0.0005 and abs(s.push_force) > c.stuck_n
                 and s.gap - self.last_gap < 0.00012 * travel_ticks)
        self.stuck_steps = self.stuck_steps + ticks if stuck and contact else 0
        self.last_gap = s.gap
        # 长距离推拨后航向和滑移误差会累积，达到试插宽度即先回正试探。
        long_push = self.push and s.gap - self.initial_gap > 0.008 and s.guide_gap >= 0.0206
        # 余量不足只能在开口已够时提前试插，不能单独触发换向。
        near_edge = contact and margins[i] <= c.boundary_reserve_m
        self.opened |= long_push or s.guide_gap >= 0.0215 or h < 0.037 or (
            (near_edge or self.stalled >= 8) and s.guide_gap >= 0.02045)
        # 未知夹持高度可能让低边已触顶而名义高度始终略高于进入阈值。
        # 同一入口高度带内反复承载后转入限速横拨，抬离时清空计数。
        if not (self.push or self.opened or self.retract) and 0.04045 <= h < 0.0412:
            self.edge_loads += ticks * int(load > c.edge_n)
        else:
            self.edge_loads = 0
        self.push = not self.opened and (h < 0.04045 or self.edge_loads >= 3 or self.push and h < 0.0412)
        if self.push and (self.stalled >= 14 or self.stuck_steps >= 8) and not self.retry:
            # 持续接触仍无进展时，先卸载、抬离，再从另一侧重新引导。
            self.retry = self.retract = True
        if self.retract or not self.push:
            self.stalled = self.stuck_steps = 0
        if self.retract:
            if h < 0.0422:
                return np.array([0.0, 0.0, 0.001, 0.0, 0.0, 0.0])
            self.direction *= -1
            self.push_window.clear()
            self.retract = False
        # 仿真测点是腕部。真机在测点已知时预先变换到底面中心，未知时禁用力矩微调。
        if c.moment_arm_m is not None and not c.magnitude_only:
            moment = s.wrench[4] - c.moment_arm_m * s.wrench[0]
            retain = 0.5**ticks
            self.moment = retain * self.moment + (1 - retain) * moment
            if self.opened and 0.038 < h < 0.041 and s.wrench[2] > c.trim_n:
                change = np.clip(0.035 * self.moment, -0.00032, 0.00032)
                self.trim = np.clip(self.trim + ticks * change, -0.0018, 0.0018)
        if self.blocked_steps >= 12:
            # 估计已打开但仍顶住时，先卸载，再按当前力矩修正后的中心试插。
            self.blocked_steps = 0
            return np.array([0.0, 0.0, 0.0008, 0.0, 0.0, 0.0])
        lag = s.reference - s.tcp + s.command_offset - s.offset
        return guidance(s.tip, s.rotation, s.center, s.axis, s.guide_gap, load, lag, self,
                        height_shift=s.geometry.height - 0.040, reference_rotation=s.reference_rotation)


def guidance(tip, rotation, center, axis, gap, load, lag, contact=None, *, height_shift=0.0, reference_rotation=None):
    """开口不足时用一条底边引导入槽，避免水平压住两个顶面。"""
    h = tip[2] - height_shift
    desired = np.array([axis, [-axis[1], axis[0], 0.0], [0.0, 0.0, 1.0]]).T
    error = center[:2] - tip[:2]
    narrow = gap < 0.0206 and h > 0.037
    entered = h < 0.04025
    sign = 1
    if contact:
        sign = contact.direction
        narrow, entered = not contact.opened, contact.push
        error += contact.trim * axis[:2]
    if narrow:
        # 绕通道切向倾斜。先让低边避开顶面，进入后再向外拨动。
        desired = desired @ rotation_matrix(np.array([0.0, sign * (0.095 if contact else 0.065), 0.0]))
        shift = (0.020 - gap) * 0.5 + (0.003 if entered else 0.00065)
        if contact and not entered:
            shift += 0.001
        error += sign * (shift if entered else -shift) * axis[:2]
    turn = rotation_vector(desired, rotation)
    c = contact.settings if contact else ContactSettings()
    # 参考滞后包含伺服尚未走完的距离。接近入口时提前刹车，受阻时卸载。
    goal = 0.03995 if entered and np.linalg.norm(turn) > 0.02 and h > 0.038 else BOTTOM_TARGET - height_shift
    if narrow:
        goal = 0.04
    if h > 0.04025 and not (contact and entered) and (np.linalg.norm(error) > 0.0004 or np.linalg.norm(turn) > 0.012):
        goal = 0.042
    dz = np.clip(0.75 * (goal - h) - lag[2], -0.002, 0.00035)
    if narrow and entered:
        dz = np.clip(0.5 * ((0.04015 if contact else 0.04) - h) - 0.5 * lag[2], -0.0001, 0.00015)
    if not narrow and 0.038 < h < 0.044:
        # 槽口已打开，在回正和对准完成前限制下插速度。
        dz = max(dz, -0.00045)
        if abs(error @ axis[:2]) > 0.00035 or np.linalg.norm(turn) > 0.014:
            dz = np.clip(0.0403 - h - lag[2], -0.0002, 0.0004)
    # 轻触后逐渐减速，达到调节目标时停止下压，持续增载才逐渐上抬。
    slow = np.clip((load - c.onset_n) / (c.trim_n - c.onset_n), 0., 1.)
    relief = np.clip((load - c.trim_n) / (c.relief_n - c.trim_n), 0., 1.)
    # 先匹配实际每帧可下发的位移，再缩放。否则低速真机会在大部分调节区间一直限幅。
    dz = max(dz, -c.axial_step_m)
    if dz < 0:
        dz *= 1. - slow
    if relief > 0:
        dz = max(dz, min(0.0005, c.axial_step_m) * relief)
    # 低跟随有多个周期的滞后。状态切换始终看实测姿态，增量扣除尚未执行完的参考量。
    if reference_rotation is not None:
        turn = rotation_vector(desired, reference_rotation)
        error -= lag[:2]
    elif not (narrow and entered):
        error -= (0.30 / 0.55) * lag[:2]
    lateral = np.clip(0.55 * error, -0.0015, 0.0015)
    if narrow and entered:
        lateral = np.clip(0.38 * error, -0.00045, 0.00045)
    return np.r_[lateral, dz, np.clip(0.42 * turn, -0.012, 0.012)]


def combine(base, residual, offset):
    """先合成动作再旋转力臂，避免调整姿态时插入端大幅横移。"""
    delta = base + residual
    rotation = rotation_matrix(delta[3:])
    return delta[:3] + offset - rotation @ offset, delta[3:]


SCALE = np.array([0.0018, 0.0018, 0.0026, 0.014, 0.014, 0.018])
FIELDS = (
    ('slot_error', 2),
    ('height', 2),
    ('gap', 1),
    ('yaw', 2),
    ('tilt_yaw', 3),
    ('side_positions', 4),
    ('jaw', 1),
    ('wrench', 6),
    ('tracking', 3),
    ('base', 6),
    ('previous', 6),
)


# 每帧同一周期的动作、伺服接受量和运动响应。首帧之前用全零且 valid=0 填充。
FRAME_FIELDS = (
    ('wrench', 6),
    ('tracking', 3),
    ('jaw', 1),
    ('action', 6),
    ('commanded', 6),
    ('executed', 6),
    ('ik_fraction', 1),
    ('valid', 1),
)
FRAME_SIZE = sum(n for _, n in FRAME_FIELDS)
CURRENT_FIELDS = FIELDS + (('guide', 10), ('initial_xy_gap', 5), ('fresh', 2), ('vision_age', 2), ('confidence', 2))
ACTIONS = ('across', 'along', 'lift', 'pitch', 'yaw', 'compliance')
ACTION_SCALE = np.array([0.0012, 0.00075, 0.0016, 0.012, 0.014, 0.00065])


def fields(history_steps):
    return CURRENT_FIELDS + (('interaction', FRAME_SIZE * history_steps),)


class ContactHistory:
    """每个控制周期仅更新一次。所有数据截至本次决策前。"""

    def __init__(self, s, steps, *, wrist=False):
        self.guide = ContactGuide.start(s)
        self.frames = deque([np.zeros(FRAME_SIZE)] * (steps - 1), maxlen=steps)
        self.last = s
        self.wrist = wrist
        self.look = None
        self.reobserved = False
        self.view_wait = 0

    def _reobserve(self, s, estimate, now):
        """仅腕部模式允许一次主动复拍。每一段运动均经原伺服并消耗回合时间。"""
        g = self.guide
        if self.look is None:
            stuck = g.blocked_steps >= 5 or (g.retry and g.stalled >= 12)
            if self.view_wait or not stuck or not np.any(now - estimate.last_seen > 0.4):
                return None
            self.look = 'lift'
            g.push = False
        # 抬离侧块，回正后再横移，限制请求以免转动工具时扫过入口。
        turn = np.clip(rotation_vector(np.eye(3), s.rotation), -0.012, 0.012)
        dz = np.clip(0.061 - s.tip[2], -0.0015, 0.0015)
        if self.look == 'lift':
            if s.tip[2] < 0.060 or np.linalg.norm(turn) > 0.003:
                return np.r_[0.0, 0.0, dz, turn]
            self.look = 'capture'
        if self.look == 'capture':
            error = np.asarray(OBSERVATION_TCP[:2]) - s.tcp[:2]
            if np.linalg.norm(error) <= 0.0006:
                self.view_wait += 1
            if not self.view_wait or (not estimate.visible.all() and self.view_wait < 8):
                return np.r_[error - (s.reference - s.tcp)[:2], dz, turn]
            self.reobserved = bool(estimate.visible.all())
            self.look = 'return'
            g.opened = s.guide_gap >= 0.0206
            g.initial_gap = g.last_gap = g.best_gap = s.gap
            g.blocked_steps = g.stalled = 0
            g.trim = g.moment = 0.0
        error = CENTER - s.tcp[:2]
        if np.linalg.norm(error) > 0.0006:
            return np.r_[error - (s.reference - s.tcp)[:2], dz, turn]
        self.look = None
        return None

    def observe(self, s, action, estimate, now, command, fraction):
        g = self.guide
        margins = g.margins(s)
        look_motion = self._reobserve(s, estimate, now) if self.wrist else None
        s.base = g.update(s, margins) if look_motion is None else look_motion
        current = s.encode(action)
        motion = np.r_[s.tcp - self.last.tcp, rotation_vector(s.tool, self.last.tool)]
        self.last = s
        self.frames.append(np.r_[current[15:24], current[14], action, command / SCALE, motion / SCALE, fraction, 1.0])
        initial_xy = estimate.initial[:, :2] - CENTER - [[-SPACING / 2, 0.0], [SPACING / 2, 0.0]]
        state = np.r_[
            g.direction,
            g.push,
            g.opened,
            g.trim / 0.001,
            g.moment / 0.01,
            g.stalled / 14,
            g.retry,
            g.retract,
            margins / 0.002,
            initial_xy.ravel() / 0.005,
            (estimate.initial_gap - PEG[0]) / 0.005,
            estimate.visible,
            (now - estimate.last_seen) / 4.0,
            estimate.confidence,
        ]
        return np.clip(np.concatenate([current, state, *self.frames]), -3.0, 3.0).astype(np.float32)


@dataclass
class Sensors:
    tcp: np.ndarray
    tool: np.ndarray
    reference: np.ndarray
    width: float
    wrench: np.ndarray
    centers: np.ndarray
    rotations: np.ndarray
    geometry: InsertionGeometry = InsertionGeometry()
    reference_tool: np.ndarray | None = None
    push_delta: float = 0.  # 本帧已确认的推拨位移，米

    def __post_init__(self):
        # 从本体与预夹持几何估计插入端，不读取仿真夹持滑移真值。
        self.rotation = self.tool @ DOWN
        self.offset = self.tool @ self.geometry.tip_tcp
        self.command_offset = self.offset if self.reference_tool is None else self.reference_tool @ self.geometry.tip_tcp
        self.reference_rotation = None if self.reference_tool is None else self.reference_tool @ DOWN
        self.tip = self.tcp + self.offset - [0., 0., self.geometry.table]
        self.lowest, self.highest = bottom_clearances(self.tip[2], self.rotation, self.geometry.peg)
        self.center, self.axis, self.gap, self.yaw = slot(
            self.centers, self.rotations, self.geometry.edge, height=self.geometry.height
        )
        # tool 将工具轴转入 Task（仿真为世界系）。rotation 是物块姿态，不能用于变换力。
        self.push_force = float(self.axis @ self.tool @ self.wrench[:3])
        # 入口控制律沿用 40 mm 高、20 mm 宽的基准，实际深度和间隙始终保留实测值。
        self.guide_height = self.tip[2] - (self.geometry.height - 0.040)
        self.guide_gap = self.gap - (self.geometry.peg[0] - 0.020)

    def contact_travel(self, sign):
        """当前倾斜底边超出该侧内壁的距离。间隙已包含侧块偏航投影。"""
        g = self.geometry
        edge = self.tip + sign * g.peg[0] / 2 * self.rotation[:, 0]
        tangent = np.array([-self.axis[1], self.axis[0], 0.])
        offset = edge - self.centers[int(sign > 0)]
        if edge[2] > g.height or abs(offset @ tangent) >= (g.edge + g.peg[1]) / 2:
            return 0.
        return max(0., sign * ((edge - self.center) @ self.axis) - self.gap / 2)

    def possible_centers(self, guide):
        """计入尚未确认的最大可能外移，仅用于余量和行程检查。"""
        if guide is None or not (guide.push or guide.retract):
            return self.centers
        sign = guide.direction
        centers = self.centers.copy()
        centers[int(sign > 0)] += sign * self.axis * self.contact_travel(sign)
        return centers

    @cached_property
    def base(self):
        """原版无状态控制。启用历史时由 ContactHistory 写入同帧的接触动作。"""
        return guidance(
            self.tip, self.rotation, self.center, self.axis, self.guide_gap, self.wrench[2], self.reference - self.tcp,
            height_shift=self.geometry.height - 0.040
        )

    def encode(self, previous):
        h = self.tip[2]
        obs = np.r_[
            (self.center[:2] - self.tip[:2]) / 0.003,
            h / self.geometry.height,
            (h - self.geometry.height) / 0.005,
            (self.gap - self.geometry.peg[0]) / 0.005,
            self.yaw / 0.15,
            self.rotation[:2, 2] / 0.05,
            self.rotation[1, 0] / 0.15,
            ((self.centers[:, :2] - CENTER - [[-SPACING / 2, 0.0], [SPACING / 2, 0.0]]) / 0.005).ravel(),
            (self.width - self.geometry.peg[1]) / 0.001,
            self.wrench / [0.5, 0.5, 0.8, 0.12, 0.12, 0.03],
            (self.reference - self.tcp) / 0.004,
            self.base / SCALE,
            previous,
        ]
        return np.clip(obs, -3.0, 3.0).astype(np.float32)


def decode(action, sensors):
    """通道坐标下调整运动和横向柔顺性。力越大，最后一维调节的退让量越大。"""
    axis = sensors.axis
    tangent = np.array([-axis[1], axis[0], 0.0])
    # 接近入口时允许充分修正，离开接触区及近桌稳定阶段降低小动作增益。
    height = sensors.tip[2]
    contact = np.clip(min((0.047 - height) / 0.005, height / 0.008), 0.08, 1.0)
    gain = (0.22 + 0.78 * np.abs(action)) * np.maximum(contact, np.abs(action))
    across, along, lift, pitch, yaw, compliance = ACTION_SCALE * action * gain
    load = np.clip((sensors.tool @ sensors.wrench[:3]) @ axis / 0.5, -1.0, 1.0)
    delta = (across - compliance * load) * axis + along * tangent
    delta[2] += lift
    turn = pitch * tangent
    turn[2] += yaw
    return np.r_[delta, turn]


def potential(poses):
    rotations = matrices(poses[:, 3:])
    tip = poses[0, :3] - rotations[0, :, 2] * (PEG[2] / 2)
    center, _, gap, _ = slot(poses[1:, :3], rotations[1:], height=BLOCK[2])
    align = np.linalg.norm(tip[:2] - center[:2])
    tilt = np.linalg.norm(rotations[0, :2, 2])
    return 250 * (START_HEIGHT - max(tip[2] - TABLE, BOTTOM_TARGET)) - 250 * align - 3 * tilt + 500 * min(gap - PEG[0] - 0.0005, 0.0)


def reward(progress, wrench, margin, action, previous, reason):
    force = np.linalg.norm(wrench[:3])
    value = (
        progress
        - 0.015
        - 0.08 * max(force - 0.5, 0.0)
        - 0.015 * np.sum(action**2)
        - 0.008 * np.sum((action - previous) ** 2)
        - 0.04 * max(1 - margin / 0.001, 0.0)
    )
    if reason == 'success':
        value += 12.0
    elif reason:
        value -= 4.0 if reason == 'time_limit' else 10.0
    return float(value)


class InsertionEnv(gym.Env):
    def __init__(self, level=5, config=None, *, focus_contact=False):
        self.config = config or InsertionConfig(**settings('insertion')['environment'])
        self.focus_contact = focus_contact
        self.next_difficulty = self.config.uncertainty
        self.set_level(level)
        self.robot = InsertionRuntime(self.config, OBSERVATION_TCP, DOWN)
        self.action_space = spaces.Box(-1.0, 1.0, (len(ACTIONS),), dtype=np.float32)
        spec = fields(self.config.history_steps)
        self.observation_space = spaces.Box(-3.0, 3.0, (sum(n for _, n in spec),), dtype=np.float32)
        self.hold_ticks = round(self.config.hold_seconds / self.robot.dt)

    def set_level(self, level):
        if not 0 <= level < len(LEVELS):
            raise ValueError('Unknown insertion level')
        self.next_level = level

    def set_difficulty(self, difficulty):
        if difficulty not in range(5):
            raise ValueError('Invalid difficulty')
        self.next_difficulty = difficulty

    def close(self):
        self.robot.camera.close()

    def _capture(self):
        camera = self.robot.camera
        return camera.capture(), camera.base_pose(), self.conditions.measure

    def read_sensors(self):
        r = self.robot
        tcp, tool = r.tcp_pose()
        tare = tool.T @ DOWN @ r.tare[:3]
        wrench = r.wrench - np.r_[tare, r.tare[3:]]
        return Sensors(
            tcp,
            tool,
            self.servo.reference.copy(),
            r.gripper.get_width(),
            wrench,
            self.estimate.centers.copy(),
            self.estimate.rotations.copy(),
        )

    def _approach(self):
        """单次观察后实际执行无接触的固定移位，保留原插入阶段时间预算。"""
        r = self.robot
        r.update_probe(self.read_sensors(), TIP_OFFSET - PEG[2] / 2)
        for step in range(1, 81):
            self.servo.execute(INSERTION_TCP - self.servo.reference, r.width)
            if r.failure or not r.gripped.all() or r.pushed:
                raise RuntimeError('Unstable observation approach')
            if np.linalg.norm(r.tcp_pose()[0] - INSERTION_TCP) < 0.0004:
                self.approach_steps = step
                return
        raise RuntimeError('Observation approach timed out')

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.level = self.next_level
        self.initial = sample_sides(self.np_random, self.level)
        # 仅训练时一半回合优先采样近距离布置，仍满足原 S5 范围和边界。
        if self.focus_contact and self.level == 5 and self.np_random.random() < 0.5:
            while self.initial[1, 0] - self.initial[0, 0] > BLOCK[0] + PEG[0]:
                self.initial = sample_sides(self.np_random, self.level)
        r = self.robot
        self.difficulty = self.next_difficulty
        # 随机流与几何分离，同一种子在不同难度具有相同的初始布置。
        rng = np.random.default_rng(self.np_random.integers(2**63))
        self.conditions = sample_conditions(rng, self.difficulty)
        r.prepare(self.initial, conditions=self.conditions, tip_offset=TIP_OFFSET)
        # 仅物理监督使用初始夹持变换，策略始终使用名义值。
        tcp, tool = r.tcp_pose()
        self._grasp = tool.T @ (r.data.qpos[12:15] - tcp)
        self.servo = CartesianController(r, r.tcp_pose()[1])
        self.estimate = SlotEstimate(*self._capture())
        self._approach()
        self.estimate.visible[:] = False
        self.sensors = self.read_sensors()
        r.update_probe(self.sensors, TIP_OFFSET - PEG[2] / 2)
        self._score = potential(r.poses[-1])
        self.steps = self.held = self.lost = 0
        self.done = False
        self.previous = np.zeros(len(ACTIONS))
        self.accepted = np.zeros(6)
        self.history = ContactHistory(
            self.sensors, self.config.history_steps, wrist=self.config.observation_mode == 'wrist_hsv'
        )
        return self._observation(), dict(level=self.level, gap=self.sensors.gap)

    def _observation(self):
        return self.history.observe(
            self.sensors, self.previous, self.estimate, self.robot.data.time, self.accepted, self.servo.last_fraction
        )

    def step(self, action):
        if self.done:
            raise RuntimeError('Call reset after episode')
        if np.shape(action) != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Expected finite insertion actions')
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        before, r = self.sensors, self.robot
        self.correction = decode(action, before) if not self.history.look else np.zeros(6)
        delta, turn = combine(before.base, self.correction, before.offset)
        orientation = self.servo.orientation.copy()
        self.servo.execute(delta, r.width, delta_rotation=turn)
        self.accepted = np.r_[
            self.servo.reference - before.reference, rotation_vector(self.servo.orientation, orientation)
        ]
        self.steps += 1
        current = self.read_sensors()
        motion = self.estimate.propagate(before, current, self.history.guide)
        if self.history.wrist and self.steps % 4 == 0:
            self.estimate.observe(*self._capture())
        # 估计和控制消费同一份本体与力觉采样，避免同周期重复读取。
        self.sensors = replace(
            current, centers=self.estimate.centers.copy(), rotations=self.estimate.rotations.copy(), push_delta=motion
        )
        r.update_probe(self.sensors, TIP_OFFSET - PEG[2] / 2)
        margin, valid, depth = physical_status(r.poses, r.velocities, r.gripped)
        # 稳定保持从最近一个不合格物理步后重新累计，区域余量只参与奖励和记录。
        invalid = np.flatnonzero(~valid)
        self.held = len(valid) - 1 - invalid[-1] if invalid.size else self.held + len(valid)
        # 连续失夹可横跨两个控制周期，不能因为最后一帧重新接触而漏计。
        contacts = np.flatnonzero(r.gripped)
        longest = max(
            self.lost + (contacts[0] if contacts.size else len(valid)), np.diff(contacts).max(initial=0) - 1
        )
        self.lost = len(valid) - 1 - contacts[-1] if contacts.size else longest
        reason = r.failure
        # 真值只用于逐物理步验收，不反馈给估计器或引导器。
        if np.linalg.norm(r.poses[:, 1:, :2] - self.initial[:, :2], axis=-1).max() > MAX_PUSH:
            reason = 'push_limit'
        elif (
            longest >= round(0.1 / r.dt)
            or np.linalg.norm(r.data.qpos[12:15] - self.sensors.tcp - self.sensors.tool @ self._grasp) > 0.004
        ):
            reason = 'dropped'
        elif not reason and self.held >= self.hold_ticks:
            reason = 'success'
        elif not reason and self.steps >= self.config.max_steps:
            reason = 'time_limit'
        self.done = bool(reason)
        score = potential(r.poses[-1])
        value = reward(score - self._score, self.sensors.wrench, margin.min(), action, self.previous, reason)
        self._score = score
        self.previous = action
        info = dict(
            is_success=reason == 'success',
            termination_reason=reason,
            level=self.level,
            force_n=float(np.linalg.norm(self.sensors.wrench[:3])),
            ik_fraction=self.servo.last_fraction,
        )
        info.update(
            depth_mm=float(depth * 1000),
            margin_mm=float(margin.min() * 1000),
            hold_s=float(self.held * r.dt),
            contact=bool(r.pushed),
        )
        info['difficulty'] = self.difficulty
        return self._observation(), value, self.done and reason != 'time_limit', reason == 'time_limit', info


def contract(config):
    return dict(
        task=INSERTION_VERSION,
        guide='contact_travel_v5',
        area_half_m=list(AREA_HALF), boundary_reserve_m=BOUNDARY_RESERVE, max_push_m=MAX_PUSH,
        fields=[list(f) for f in fields(config.history_steps)],
        frame=[list(f) for f in FRAME_FIELDS],
        history_steps=config.history_steps,
        actions=list(ACTIONS),
        action_scale=ACTION_SCALE.tolist(),
        motion_scale=SCALE.tolist(),
        scene=file_sha256(INSERTION_SCENE),
        calibration=file_sha256(DEFAULT_CALIBRATION),
        support='solid_nylon', peg_m=list(PEG), side_m=list(BLOCK), tip_tcp_m=[0., 0., TIP_OFFSET],
        observation_mode=config.observation_mode,
        control_period=config.control_period,
        observation_tcp=list(OBSERVATION_TCP),
        hsv=[[list(lo), list(hi)] for lo, hi in SIDE_HSV],
    )
