"""首帧 RGB-D 定位、臂爪反馈估计及物理夹持验收。"""

import copy
import math
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import REALMAN_TABLETOP, settings
from .control import (
    CartesianActionRequest,
    CartesianController,
    CartesianFeedback,
    MAX_WIDTH,
    OBSERVATION_POSE,
    SIGNS,
    observation_solution,
    width_to_angle,
)
from .simulation import Gripper, MujocoRgbdCamera, TabletopModel, advance_synchronized_cycle, initialize, require
from .vision import OrangeCubeDetector, VisualTracker, load_calibration


@dataclass(frozen=True)
class LiftConfig:
    vision_width: int
    vision_height: int
    vision_timeout: float
    vision_hold_margin: float
    vision_cube_size: float
    object_xy: tuple
    object_radius: float
    lift_height: float
    height_tolerance: float
    hold_seconds: float
    max_steps: int
    action_scale: float
    control_period: float
    physics_timestep: float
    joint_step: float
    cartesian_smoothing: float
    max_reference_lag: float
    initial_width: float
    jaw_margin: float
    jaw_delta_scale: float
    workspace_low: tuple
    workspace_high: tuple
    vision_lift_margin_m: float

    observation_tcp = OBSERVATION_POSE.tcp_m
    tcp_request_speed_limit_m_s = REALMAN_TABLETOP.onsite_guarded_tcp_speed_m_s

    def __post_init__(self):
        calibration = load_calibration()
        if (self.vision_width, self.vision_height) != (REALMAN_TABLETOP.camera_width, REALMAN_TABLETOP.camera_height):
            raise ValueError('D435 resolution mismatch')
        if (
            self.vision_cube_size != calibration.cube_edge_m
            or calibration.cube_edge_m != REALMAN_TABLETOP.cube_edge_m
            or len(calibration.hsv_ranges) != 1
            or not 0 <= self.vision_lift_margin_m <= 0.005
            or not 0.067 <= self.vision_timeout <= 0.5
            or not 0 <= self.vision_hold_margin <= 2
        ):
            raise ValueError('Invalid vision settings')
        lo, hi = calibration.hsv_ranges[0]
        object.__setattr__(self, 'vision_hsv_low', lo)
        object.__setattr__(self, 'vision_hsv_high', hi)
        if not 0 < self.jaw_delta_scale <= 0.003:
            raise ValueError('Invalid jaw increment')
        if not (
            0.001 <= self.action_scale <= 0.005
            and 0 < self.cartesian_smoothing <= 1
            and 0.001 <= self.max_reference_lag <= 0.015
        ):
            raise ValueError("Invalid Cartesian control profile")
        if self.control_period != 0.05 or self.physics_timestep != 0.001:
            raise ValueError("Protected control cycle must contain 50 one-ms physics steps")
        if not (
            0 < self.joint_step <= math.pi / 360
            and 0.021 <= self.initial_width <= 0.064
            and 0.001 <= self.jaw_margin <= 0.005
        ):
            raise ValueError("Invalid actuator bounds")
        if not (
            0.005 <= self.lift_height <= 0.08
            and 0 < self.height_tolerance < self.lift_height / 2
            and 0.1 <= self.hold_seconds <= 5
            and 0 <= self.object_radius <= 0.02
        ):
            raise ValueError("Invalid task parameters")

        low, high = np.asarray(self.workspace_low), np.asarray(self.workspace_high)
        if (
            len(self.object_xy) != 2
            or not np.isfinite(self.object_xy).all()
            or self.max_steps < 1
            or low.shape != (3,)
            or high.shape != (3,)
            or not np.isfinite([low, high]).all()
            or np.any(low >= high)
            or np.any(self.observation_tcp < low)
            or np.any(self.observation_tcp > high)
        ):
            raise ValueError('Invalid tabletop workspace')


def sample_object_xy(rng, config):
    """按原采样次序在工位圆盘内均匀取世界系 XY（m）。"""
    angle = rng.uniform(0, 2 * np.pi)
    radius = config.object_radius * np.sqrt(rng.uniform())
    return np.asarray(config.object_xy) + radius * np.array([np.cos(angle), np.sin(angle)])


def stable_lift_contact(config, goal, row, forces, bilateral):
    """物理步的保持判据。双侧接触、净空、位置和速度须同时达标。"""
    position = np.asarray(row['object_position_m'])
    velocity = np.asarray(row['object_qvel'])
    required = config.lift_height
    return (
        bilateral
        and forces[2] < 0.001
        and row['support_clearance_m'] >= required - config.height_tolerance
        and np.linalg.norm((position - goal)[:2]) < 0.003
        and np.linalg.norm(velocity[:3]) < 0.002
        and np.linalg.norm(velocity[3:]) < 0.1
    )


JAW_WIDTH_SCALE_M = 0.06621735660659232
VISION_OBSERVATION_FIELDS = (
    ('tcp_base_relative', 3),
    ('tcp_velocity', 3),
    ('rgbd_object_tcp_relative', 3),
    ('rgbd_goal_object_relative', 3),
    ('rgbd_object_velocity', 3),
    ('rgbd_surface_normal', 3),
    ('gripper_width_velocity_reference', 3),
    ('visual_grip_confidence', 1),
    ('rgbd_detection_confidence', 1),
    ('rgbd_measurement_age', 1),
    ('visual_hold_progress', 1),
    ('cartesian_tracking_error', 3),
    ('ik_fraction', 1),
)


def make_visual_tracker(config):
    detector = OrangeCubeDetector(
        edge_m=config.vision_cube_size,
        hsv_low=config.vision_hsv_low,
        hsv_high=config.vision_hsv_high,
        compensate_tilt=True,
    )
    return VisualTracker(detector, timeout=config.vision_timeout)


def decode_cartesian_action(action, config, previous_jaw_reference_m):
    """在 Base 系解释动作。仿真的限速由笛卡尔控制器执行。"""
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (4,) or not np.isfinite(action).all() or np.any(abs(action) > 1):
        raise ValueError("Expected four normalized Lift actions")
    if previous_jaw_reference_m is None or not np.isfinite(previous_jaw_reference_m) or previous_jaw_reference_m < 0:
        raise ValueError("Invalid previous jaw reference")
    width = float(
        np.clip(
            previous_jaw_reference_m + action[-1] * config.jaw_delta_scale,
            config.jaw_margin,
            JAW_WIDTH_SCALE_M - config.jaw_margin,
        )
    )
    delta = (action[:3] * config.action_scale).astype(float)
    return CartesianActionRequest(delta, width)


def visual_grip_and_hold(
    visual,
    offset,
    goal_error,
    *,
    width,
    jaw_reference,
    cube_size,
    timeout,
    previous_grip,
    previous_hold,
    dt,
    grip_contact=None,
):
    """由视觉估计和本体量更新夹持置信度与保持时间（秒）。"""
    enclosure = np.exp(
        -((np.linalg.norm(offset[:2]) / 0.006) ** 2) - (max(0.0, abs(offset[2] + 0.003) - 0.012) / 0.01) ** 2
    )
    aperture = np.exp(-(((width - cube_size) / 0.004) ** 2))
    compression = (
        np.clip((width - jaw_reference - 0.010) / 0.010, 0, 1) if grip_contact is None else float(grip_contact)
    )
    measured_grip = float(enclosure * aperture * compression * visual['confidence'])
    alpha = 1 - np.exp(-dt / 0.08) if dt else 1.0
    grip = previous_grip
    grip += alpha * (measured_grip - grip)
    stable = (
        visual['visible']
        and visual['age'] <= timeout
        and np.linalg.norm(goal_error[:2]) < 0.003
        and abs(goal_error[2]) < 0.001
        and np.linalg.norm(visual['velocity_m_s']) < 0.0015
        and grip > 0.5
        and grip_contact is not False
    )
    hold = previous_hold + dt if stable else 0.0
    return grip, hold


def encode_visual_observation(
    tcp,
    tcp_velocity,
    offset,
    goal_error,
    visual,
    *,
    width,
    width_speed,
    jaw_reference,
    grip,
    hold,
    timeout,
    hold_required,
    tracking_error,
    ik_fraction,
):
    """按既有顺序和尺度编码 29 个视觉控制通道，输出 float32。"""
    return np.concatenate(
        [
            tcp / 0.5,
            tcp_velocity / 0.05,
            np.arcsinh(offset / 0.01),
            np.arcsinh(goal_error / 0.01),
            visual['velocity_m_s'] / 0.05,
            visual['normal'],
            [width / JAW_WIDTH_SCALE_M, width_speed / 0.04, jaw_reference / JAW_WIDTH_SCALE_M],
            [grip, visual['confidence'], min(visual['age'] / timeout, 2.0)],
            [min(hold / hold_required, 1.0)],
            tracking_error / 0.01,
            [ik_fraction],
        ]
    ).astype(np.float32)


class VisualPolicyObserver:
    """两端共用首帧目标、物体估计、夹持置信度和保持时间。"""

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.goal_base_m = None
        self.last_timestamp_s = None
        self.grip = 0.0
        self.hold_s = 0.0
        self.visual_state = None
        self.initial_detection = None
        self.grasp_tcp_m = None

    @property
    def needs_camera(self):
        return self.initial_detection is None

    def observe(self, sample: CartesianFeedback, visual):
        if self.initial_detection is None:
            if visual is None or not visual['visible'] or visual['expired']:
                raise ValueError('Initial-only policy requires a fresh, detected RGB-D cube')
            self.initial_detection = visual
        else:
            if (
                self.visual_state['expired']
                or sample.timestamp_s - self.last_timestamp_s > self.config.vision_timeout
            ):
                raise ValueError('Initial-only estimate interrupted; reset and detect the cube again')
            # 接触前使用起始测量。确认夹持后，只根据实测 TCP 位移
            # 推算方块中心，保持原始相对偏移。该假设无法检测夹指中的隐蔽滑移。
            position = self.initial_detection['position_m']
            velocity = np.zeros(3)
            if self.grasp_tcp_m is not None:
                position = position + (sample.tcp_base_m - self.grasp_tcp_m)
                velocity = sample.tcp_velocity_base_m_s
            visual = dict(
                self.initial_detection,
                position_m=position,
                velocity_m_s=velocity,
                age=0.0,
                object_estimate_source='tcp_with_grip' if self.grasp_tcp_m is not None else 'initial_rgbd',
            )
        value, self.goal_base_m, self.grip, self.hold_s = advance_visual_observation(
            self.config,
            sample,
            visual,
            goal_base_m=self.goal_base_m,
            previous_time_s=self.last_timestamp_s,
            grip=self.grip,
            hold_s=self.hold_s,
        )
        if self.grasp_tcp_m is None and self.grip > 0.5:
            self.grasp_tcp_m = sample.tcp_base_m.copy()
        elif self.grasp_tcp_m is not None and self.grip < 0.3 and sample.grip_contact is None:
            # 真机传输层处理暂时的持力下降，代理估计则在丢失夹持后结束。
            visual = dict(visual, expired=True, visible=False)
        self.visual_state = visual
        self.last_timestamp_s = sample.timestamp_s
        return value


def advance_visual_observation(config, sample, visual, *, goal_base_m, previous_time_s, grip, hold_s):
    """共用两端的首帧目标、视觉保持逻辑和编码，回传本周期的观测与状态。"""
    dt = 0.0 if previous_time_s is None else sample.timestamp_s - previous_time_s
    if dt < 0:
        raise ValueError('Policy observation timestamps must be monotonic')
    position = visual['position_m']
    if goal_base_m is None:
        # 目标取中心高度，少量余量给倾斜后更低的方块底角。独立物理验收照原条件执行。
        goal_base_m = position + np.array([0.0, 0.0, config.lift_height + config.vision_lift_margin_m])
    offset = position - sample.tcp_base_m
    goal_error = goal_base_m - position
    grip, hold_s = visual_grip_and_hold(
        visual,
        offset,
        goal_error,
        width=sample.gripper_width_m,
        jaw_reference=sample.jaw_reference_m,
        cube_size=config.vision_cube_size,
        timeout=config.vision_timeout,
        previous_grip=grip,
        previous_hold=hold_s,
        dt=dt,
        grip_contact=sample.grip_contact,
    )
    value = encode_visual_observation(
        sample.tcp_base_m,
        sample.tcp_velocity_base_m_s,
        offset,
        goal_error,
        visual,
        width=sample.gripper_width_m,
        width_speed=sample.gripper_width_velocity_m_s,
        jaw_reference=sample.jaw_reference_m,
        grip=grip,
        hold=hold_s,
        timeout=config.vision_timeout,
        hold_required=config.hold_seconds + config.vision_hold_margin,
        tracking_error=sample.tcp_reference_base_m - sample.tcp_base_m,
        ik_fraction=sample.ik_fraction,
    )
    return value, goal_base_m, grip, hold_s


REWARD = dict(
    name='cartesian_task_v10',
    gamma=0.999,
    scale=0.1,
    success=1000.0,
    safety=20.0,
    dropped=20.0,
    step=0.01,
    action_l2=0.005,
    rejection=0.02,
    aperture=0.5,
    over_open_fraction=0.03,
    dense_reach=0.1,
    dense_cage=0.1,
    dense_pinch=0.1,
    dense_grip=0.2,
    dense_height=0.4,
    approach_clearance_m=0.05,
    grasp_offset_z_m=0.003,
    approach_xy_scale_m=0.015,
    cage_xy_scale_m=0.01,
    cage_z_scale_m=0.015,
    pinch_xy_scale_m=0.004,
    pinch_z_scale_m=0.005,
)


def quantities(info, config):
    """将实际位姿、开口和接触力转换为各奖励项使用的有界特征。"""
    position = np.asarray(info['object_position_m'])
    goal = np.asarray(info['object_goal_m'])
    offset = np.asarray(info['tcp_position_m']) - position
    distance = float(np.linalg.norm(offset))
    grip = float(np.clip(min(info['contact_forces_n'][:2]) / 0.12, 0, 1))
    required = config.lift_height
    height = float(np.clip(info['clearance_m'] / required, 0, 1))
    xy = float(np.linalg.norm((position - goal)[:2]))
    alignment = float(np.exp(-xy / 0.01))
    hold = float(np.clip(info['hold_seconds'] / config.hold_seconds, 0, 1))
    orientation = 0.0
    oriented = 1.0
    lateral = float(np.linalg.norm(offset[:2]))
    height_error = float(offset[2] - REWARD['grasp_offset_z_m'])
    # 目标上方的期望间隙随横向对齐平滑减小，使策略先越过桌面再靠近夹取点。
    desired_height = REWARD['grasp_offset_z_m'] + REWARD['approach_clearance_m'] * (
        1 - np.exp(-((lateral / REWARD['approach_xy_scale_m']) ** 2))
    )
    approach_distance = float(np.hypot(lateral, offset[2] - desired_height))
    cage = float(
        np.exp(-((lateral / REWARD['cage_xy_scale_m']) ** 2) - (height_error / REWARD['cage_z_scale_m']) ** 2)
        * oriented
    )
    readiness = float(
        np.exp(-((lateral / REWARD['pinch_xy_scale_m']) ** 2) - (height_error / REWARD['pinch_z_scale_m']) ** 2)
        * oriented
    )
    desired = 0.06 - 0.04 * readiness
    width = info['gripper_width_m']
    # Premature closure is costly; an aligned open jaw can safely learn closure.
    aperture_error = float((max(desired - width, 0) + REWARD['over_open_fraction'] * max(width - desired, 0)) / 0.06)
    pinch = float(readiness * np.clip((0.06 - width) / 0.04, 0, 1))
    return dict(
        distance=distance,
        grip=grip,
        height=height,
        alignment=alignment,
        xy=xy,
        aperture_error=aperture_error,
        hold=hold,
        orientation=orientation,
        approach_distance=approach_distance,
        cage=cage,
        pinch=pinch,
        desired_width_m=desired,
    )


def potential(info, config):
    """按任务进度合成单状态的非负势函数。"""
    f = quantities(info, config)
    # Bounded and nonnegative: discounting a far-away negative potential used
    # to create a positive reward for doing nothing at the observation pose.
    return float(
        8 * (1 - np.clip(f['approach_distance'] / 0.6, 0, 1))
        + 3 * f['cage']
        + 2 * f['pinch']
        + 2 * f['grip']
        + 8 * f['height'] * f['alignment'] * f['grip']
        + 2 * f['orientation']
    )


def calculate(previous, info, terminated, action, config):
    """给定上一步势值和本次转移，返回总奖励及明细，终止转移使用零后继势。"""
    f = quantities(info, config)
    terms = dict(
        potential=REWARD['gamma'] * (0.0 if terminated else potential(info, config)) - previous,
        reach=REWARD['dense_reach'] * np.exp(-f['approach_distance'] / 0.1),
        ready=REWARD['dense_cage'] * f['cage'],
        pinch=REWARD['dense_pinch'] * f['pinch'],
        grip=REWARD['dense_grip'] * f['grip'],
        height=REWARD['dense_height'] * f['grip'] * f['height'] * f['alignment'],
        alignment=-0.05 * f['grip'] * min(f['xy'] / 0.003, 5),
        aperture=-REWARD['aperture'] * f['aperture_error'],
        hold=-0.01 * f['grip'] * f['height'] * (1 - f['hold']),
        step=-REWARD['step'],
        action=-REWARD['action_l2'] * float(np.asarray(action[:-1]) @ np.asarray(action[:-1])),
        rejected=-REWARD['rejection'] * (info['ik_fraction'] == 0),
        speed=-0.05 * f['grip'] * (f['height'] >= 1) * min(np.linalg.norm(info['object_velocity_m_s']) / 0.002, 3),
        success=REWARD['success'] * info['is_success'],
        safety=-REWARD['safety'] * info['is_safety_failure'],
        dropped=-REWARD['dropped'] * (info['termination_reason'] == 'dropped'),
    )
    terms = {k: float(v * REWARD['scale']) for k, v in terms.items()}
    result = float(sum(terms.values()))
    if not np.isfinite(result):
        raise ValueError('Nonfinite reward')
    return result, terms


def move_to_observation(runtime, tick=None):
    """执行零位到观察位的轨迹和稳定阶段，返回耗时、实际位姿与策略交接报告。"""
    q, rotation = observation_solution(runtime)
    start = runtime.data.ctrl[runtime.actuator_ids].copy()
    initial_q = runtime.data.qpos[runtime.kinematics.qadr].copy()
    require(
        np.max(abs(start)) < 1e-12 and np.max(abs(initial_q)) < 1e-12,
        'Traditional setup must start from the zero pose',
    )
    cfg = runtime.config
    period = cfg.control_period
    duration = max(1.0, 1.875 * float(np.max(abs(q - start))) / (cfg.joint_step / period))
    cycles = math.ceil(duration / period)
    initial_time = float(runtime.data.time)
    if tick:
        tick(runtime, 'traditional_startup')
    # 五次时间缩放使起末速度与加速度平滑归零，再单独确认伺服已稳定。
    for index in range(cycles):
        t = (index + 1) / cycles
        alpha = t * t * t * (10 + t * (-15 + 6 * t))
        runtime.advance(start + alpha * (q - start), cfg.initial_width)
        if tick:
            tick(runtime, 'traditional_startup')
    stable = 0
    for index in range(80):
        runtime.advance(q, cfg.initial_width)
        if tick:
            tick(runtime, 'traditional_settle')
        p, r = runtime.tcp_pose()
        good = (
            np.linalg.norm(p - cfg.observation_tcp) < 0.001
            and np.linalg.norm(runtime.rotation_error(rotation, r)) < 0.01
            and np.max(abs(runtime.data.qvel[runtime.kinematics.vadr])) < np.deg2rad(0.1)
        )
        stable = stable + 1 if good else 0
        if stable >= 4:
            break
    require(stable >= 4, 'Observation pose did not settle')
    return dict(simulated_seconds=float(runtime.data.time) - initial_time, cycles=cycles + index + 1), rotation


class TabletopRuntime(TabletopModel):
    """prepare 初始化活跃物理状态，advance 推进一个控制周期的 50 个物理步。"""

    def __init__(self, config):
        super().__init__(config)
        self._prepared = False

    def reset_zero(self, object_xy):
        self._prepared = False
        self.data = initialize(self.model)
        self.data.qpos[self.kinematics.qadr] = 0
        self.data.ctrl[self.actuator_ids] = 0
        angle = width_to_angle(self.config.initial_width)
        for name, sign in SIGNS.items():
            self.data.qpos[self.model.joint(name).qposadr[0]] = sign * angle
        self.data.ctrl[self.model.actuator('eg2_position').id] = angle
        self.data.qpos[self.object_qadr : self.object_qadr + 7] = [*object_xy, self.table_height + 0.01, 1, 0, 0, 0]
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self._new_monitors()
        self.contact_policy.check(self.data)

    def _new_monitors(self):
        self.gripper = Gripper(self.model, self.data, contact_policy=self.contact_policy, reference_speed=0.5)
        self.contact_probe = mujoco.MjData(self.model)
        self._grasp_forces = np.zeros(3)

    def get_joint_state(self):
        """读取六轴实际位置（rad）、速度（rad/s）和上次控制参考（rad）的副本。"""
        return dict(
            position_rad=self.data.qpos[self.kinematics.qadr].copy(),
            velocity_rad_s=self.data.qvel[self.kinematics.vadr].copy(),
            reference_rad=self.data.ctrl[self.actuator_ids].copy(),
        )

    def get_gripper_state(self):
        """读取实际开口（m）及开口速度（m/s）。"""
        return dict(width_m=self.gripper.get_width(), velocity_m_s=self.gripper.get_velocity())

    def tcp_pose(self):
        """返回工具中心点在世界系的位置（m）及工具到世界系的姿态矩阵。"""
        site = self.kinematics.site_id
        return self.data.site_xpos[site].copy(), self.data.site_xmat[site].reshape(3, 3).copy()

    def tcp_velocity(self):
        """通过 site 线速度雅可比与广义速度，返回世界系 TCP 线速度（m/s）。"""
        jac = np.empty((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac, None, self.kinematics.site_id)
        return jac @ self.data.qvel

    def forces(self):
        """返回左、右夹指向内夹持力与桌面支撑力（N）的副本。"""
        return self._grasp_forces.copy()

    def reference_is_safe(self, target, *, held=None):
        if held is None:
            held = min(self.forces()[:2]) > 0.005
        return super().reference_is_safe(target, held=held)

    def advance(self, target, width, observer=None):
        # target 是本周期关节参考（rad），width 是目标开口（m）。接触监控按每个物理步更新。
        target = np.asarray(target, dtype=float)
        start = self.data.ctrl[self.actuator_ids]
        require(np.max(abs(target - start)) <= self.config.joint_step + 1e-9, 'Unbounded joint-reference step')
        self.gripper.set_width(float(np.clip(width, self.config.jaw_margin, MAX_WIDTH - self.config.jaw_margin)))

        def observe(data):
            # mj_kinematics 更新夹指的几何位置，独立数据防止改写当前接触力。
            m, p, g = self.model, self.contact_probe, self.gripper
            p.qpos[:] = data.qpos
            mujoco.mj_kinematics(m, p)
            left, right = p.site_xpos[g.left], p.site_xpos[g.right]
            rotation = p.xmat[g.base].reshape(3, 3)
            axis = rotation[:, 0]
            gap = (right - left) @ axis
            forces = np.zeros(3)
            force = np.empty(6)
            for i, contact in enumerate(data.contact):
                mujoco.mj_contactForce(m, data, i, force)
                require(np.isfinite(force).all(), 'Non-finite contact force')
                kind = self.contact_policy.classify(*contact.geom)
                if kind == 'target_support':
                    forces[2] += float(force[0])
                elif gap >= 0.015 and kind in ('left_pad_target', 'right_pad_target'):
                    side = 0 if kind == 'left_pad_target' else 1
                    sign = 1.0 if contact.geom[1] == self.contact_policy.target else -1.0
                    normal = np.asarray(contact.frame).reshape(3, 3)[0]
                    forces[side] += max(0.0, float(sign * force[0] * (normal @ (axis if side == 0 else -axis))))
            self._grasp_forces = forces
            if observer:
                pos = data.qpos[self.object_qadr : self.object_qadr + 3]
                support = m.body('support').id
                n = p.xmat[support].reshape(3, 3)[:, 2]
                radius = self.cube_half_edge * np.sum(abs(p.xmat[self.object_body].reshape(3, 3).T @ n))
                clearance = (pos - p.xpos[support]) @ n - m.geom('support_top').size[2] - radius
                observer(
                    dict(
                        object_position_m=pos,
                        object_qvel=data.qvel[self.object_vadr : self.object_vadr + 6],
                        object_relative_to_pads_m=rotation.T @ (pos - (left + right) / 2),
                        support_clearance_m=clearance,
                        left_grasp_n=forces[0],
                        right_grasp_n=forces[1],
                        support_normal_n=forces[2],
                    )
                )

        return advance_synchronized_cycle(
            self.model,
            self.data,
            self.joint_ids,
            self.actuator_ids,
            target,
            self.gripper,
            physics_steps=50,
            step_observer=observe,
            max_home_delta=2 * np.pi,
        )


class LiftEnv(gym.Env):
    def __init__(self, config=None, *, startup_tick=None):
        self.config = LiftConfig(**settings("lift")['environment']) if config is None else config
        self.robot = TabletopRuntime(self.config)
        self.startup_tick = startup_tick
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (29,), np.float32)
        self.camera = MujocoRgbdCamera(
            self.robot,
            width=self.config.vision_width,
            height=self.config.vision_height,
            depth_unit_m=REALMAN_TABLETOP.depth_unit_m,
        )
        self.tracker = make_visual_tracker(self.config)
        self.observer = VisualPolicyObserver(self.config)
        self._done = True
        self._closed = False

    def reset(self, *, seed=None, options=None):
        """采样平面目标、执行固定观察位启动，并初始化夹爪参考和保持计数。"""
        if self._closed:
            raise RuntimeError('Environment closed')
        if options:
            raise ValueError('Configure reset through the serialized Config')
        super().reset(seed=seed)
        xy = sample_object_xy(self.np_random, self.config)
        self.observer.reset()
        self.tracker.reset()
        self.robot.reset_zero(xy)
        self.startup, orientation = move_to_observation(self.robot, tick=self.startup_tick)
        self.robot._prepared = True
        self.controller = CartesianController(self.robot, orientation)
        self._jaw_reference = float(self.config.initial_width)
        self._initial_object = self.robot.data.qpos[self.robot.object_qadr : self.robot.object_qadr + 3].copy()
        self.goal = self._initial_object + np.array([0, 0, self.config.lift_height])
        self._policy_start_time = float(self.robot.data.time)
        self.steps = 0
        self._stable_ticks = 0
        self._maximum_hold = 0
        self._anchor = None
        self._ever_lifted = False
        self._lost_ticks = 0
        self._max_clearance = 0.0
        self._max_grip_force = 0.0
        self._min_distance = float(np.linalg.norm(self._initial_object - self.robot.tcp_pose()[0]))
        self._required_ticks = math.ceil(self.config.hold_seconds / self.config.physics_timestep)
        self._done = False
        self._last_ik = dict(ik_fraction=1.0, ik_reason=None, physics_steps=0)
        info = self._info()
        obs = self._observation(info)
        self.previous = potential(info, self.config)
        self._last_obs = obs.copy()
        self._last_info = copy.deepcopy(info)
        return obs, info

    def _hold_tick(self, row):
        # 逐物理步累计满足任务条件的稳定时间，避免策略步之间的滑落被遗漏。
        forces = np.array([row['left_grasp_n'], row['right_grasp_n'], row['support_normal_n']])
        bilateral = min(forces[:2]) > 0.005
        self._max_clearance = max(self._max_clearance, float(row['support_clearance_m']))
        self._max_grip_force = max(self._max_grip_force, float(min(forces[:2])))
        self._ever_lifted |= bilateral and row['support_clearance_m'] > 0.003
        self._lost_ticks = self._lost_ticks + 1 if self._ever_lifted and not bilateral else 0
        good = stable_lift_contact(self.config, self.goal, row, forces, bilateral)
        relative = np.asarray(row['object_relative_to_pads_m'])
        if good and self._anchor is not None and np.linalg.norm(relative - self._anchor) >= 0.002:
            good = False
        if good:
            if self._anchor is None:
                self._anchor = relative.copy()
            self._stable_ticks += 1
            self._maximum_hold = max(self._maximum_hold, self._stable_ticks)
        else:
            self._stable_ticks = 0
            self._anchor = None

    def _info(self):
        r = self.robot
        data = r.data
        position = data.qpos[r.object_qadr : r.object_qadr + 3]
        radius = r.cube_half_edge * np.sum(abs(data.xmat[r.object_body].reshape(3, 3)[2]))
        return dict(
            tcp_position_m=r.tcp_pose()[0],
            object_position_m=position.copy(),
            object_goal_m=self.goal,
            object_velocity_m_s=data.qvel[r.object_vadr : r.object_vadr + 3].copy(),
            clearance_m=float(position[2] - r.table_height - radius),
            contact_forces_n=r.forces(),
            gripper_width_m=r.gripper.get_width(),
            hold_seconds=self._stable_ticks * 0.001,
            max_hold_seconds=self._maximum_hold * 0.001,
            max_clearance_m=self._max_clearance,
            observation_valid=True,
            **self._last_ik,
        )

    def _observation(self, info):
        robot = self.robot
        now = float(robot.data.time)
        visual = None
        if self.observer.needs_camera:
            self.tracker.update(self.camera.capture())
            visual = self.tracker.state(now)
        base_position, base_rotation = self.camera.base_pose()
        tcp_world, _ = robot.tcp_pose()
        gripper = robot.get_gripper_state()
        sample = CartesianFeedback(
            timestamp_s=now,
            tcp_base_m=base_rotation.T @ (tcp_world - base_position),
            tcp_velocity_base_m_s=base_rotation.T @ robot.tcp_velocity(),
            gripper_width_m=gripper['width_m'],
            gripper_width_velocity_m_s=gripper['velocity_m_s'],
            jaw_reference_m=self._jaw_reference,
            tcp_reference_base_m=base_rotation.T @ (self.controller.reference - base_position),
            ik_fraction=self.controller.last_fraction,
        )

        value = self.observer.observe(sample, visual)
        info['vision'] = self.observer.visual_state
        if value.shape != (29,) or not np.isfinite(value).all():
            raise ValueError("Invalid camera observation")
        return value

    def step(self, action):
        if self._closed or self._done:
            raise RuntimeError('Reset an open environment before stepping')
        action = np.asarray(action, dtype=np.float32)
        request = decode_cartesian_action(action, self.config, self._jaw_reference)
        self.steps += 1
        reason = detail = None
        start = float(self.robot.data.time)
        self._jaw_reference = request.jaw_width_m
        try:
            self._last_ik = self.controller.execute(
                request.tcp_delta_m, self._jaw_reference, observer=self._hold_tick
            )
            p, r = self.robot.tcp_pose()
            if np.linalg.norm(self.robot.rotation_error(self.controller.orientation, r)) > np.deg2rad(3):
                reason = 'safety_failure'
                detail = 'Actual TCP orientation exceeded the fixed-pose envelope'
        except (ValueError, RuntimeError, mujoco.FatalError) as exc:
            reason = 'safety_failure'
            detail = str(exc)
            self._last_ik.update(physics_steps=round((float(self.robot.data.time) - start) / 0.001))
        try:
            info = self._info()
            obs = self._observation(info)
        except (ValueError, RuntimeError, mujoco.FatalError) as exc:
            reason = 'numerical_failure'
            detail = str(exc)
            info = copy.deepcopy(self._last_info)
            info.update(observation_valid=False)
            obs = self._last_obs.copy()

        physical = self._stable_ticks >= self._required_ticks
        if reason is None:
            if not physical and (
                self._lost_ticks * 0.001 >= 0.5 or info['object_position_m'][2] < self.robot.table_height - 0.03
            ):
                reason = 'dropped'
            elif self.observer.hold_s + 1e-9 >= self.config.hold_seconds + self.config.vision_hold_margin:
                reason = 'success' if physical else 'visual_false_success'
        failure = reason in ('safety_failure', 'numerical_failure')
        if self.observer.visual_state['expired']:
            reason = 'grip_estimate_lost'
        terminated = reason is not None
        truncated = not terminated and self.steps >= self.config.max_steps
        if truncated:
            reason = 'time_limit'
        info.update(
            is_success=reason == 'success',
            termination_reason=reason,
            detail=detail,
            is_safety_failure=failure,
            physical_audit_success=bool(physical),
        )
        if reason in ('visual_false_success', 'grip_estimate_lost'):
            reward = -2.0
        else:
            reward, _ = calculate(self.previous, info, terminated, action, self.config)
        self.previous = potential(info, self.config)
        self._done = terminated or truncated
        self._last_obs = obs.copy()
        self._last_info = info
        return obs, reward, terminated, truncated, info

    def close(self):
        self.camera.close()
        self._closed = True
