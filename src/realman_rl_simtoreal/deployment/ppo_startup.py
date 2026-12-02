"""从真机停点规划传统 MoveJ，并准备到固定观察位的交接状态。"""

from dataclasses import asdict, dataclass, replace
from typing import Callable

import numpy as np

from ..hardware.realman import GripperState, RealManGripper, _MotionSnapshot
from ..hardware.realman_config import REALMAN_TABLETOP
from ..hardware.safety import MotionLimits, MotionSafetyError
from ..simulation.devices.mujoco_gripper import LINK_X, LINK_Z, MAX_WIDTH, SIGNS, width_to_angle
from ..simulation.physics.model import initialize
from ..simulation.runtime.observation_startup import observation_solution
from ..simulation.runtime.tabletop import TabletopRuntime
from .calibration import CalibrationError
from .observation_route import find_observation_route, joint_edge_samples
from .ppo_preflight import _require_policy_frames


START_GAP_TOLERANCE_M = .001
# 现场由中间开口张至 60 mm 后回报模式 1，是否到位仍与实测夹距一并核对。
JAW_IDLE_MODES = (1, 2, 3)


def empty_workcell(config):
    scene = TabletopRuntime(config)
    scene.data = initialize(scene.model)
    # 台面及臂爪几何来自实测装配。场景中的虚拟方块不参与路径保护。
    scene.data.qpos[scene.object_qadr:scene.object_qadr + 2] = (10., 10.)
    return scene


def validate_observation_setup(policy, site, *, require_zero_path=False):
    scene = empty_workcell(policy.config)
    table_z = scene.table_height - scene.base_position[2]
    if not np.isclose(table_z, site.geometry.table_z_base_m, atol=.001, rtol=0):
        raise MotionSafetyError('准备路径的模型台面高度与现场基准不符')
    _set_jaw_geometry(scene, policy.config.initial_width)
    return scene, observation_solution(scene, require_zero_path=require_zero_path)[0]


def _set_jaw_geometry(scene, width):
    # 张满的实测净距超出仿真执行器行程。这里只按同一四连杆几何放置静态碰撞体。
    angle = (width_to_angle(width) if width <= MAX_WIDTH else np.arctan2(LINK_X, LINK_Z)
             + np.arcsin((width / 2 - LINK_X) / np.hypot(LINK_X, LINK_Z)))
    for name, sign in SIGNS.items():
        scene.data.qpos[scene.model.joint(name).qposadr[0]] = sign * angle


def _require_empty_jaw(gripper, site):
    jaw = gripper.verify_ready(gripper.read_state())
    if jaw.mode not in JAW_IDLE_MODES or abs(jaw.force_g) >= site.gripper.held_force_g[0]:
        raise MotionSafetyError(f'传统启动需要停稳、无物的夹爪 · {jaw}')
    return jaw


def _startup_jaw_widths(jaw, gaps, site):
    if jaw.mode == 1 and site.gripper.open_feedback_raw[0] <= jaw.opening_raw <= site.gripper.open_feedback_raw[1]:
        return (site.geometry.jaw_open_gap_m,)
    if jaw.mode == 2 and jaw.opening_raw == site.gripper.empty_closed_feedback_raw:
        return (0.,)
    widths = [gaps.gap_from_feedback(jaw.opening_raw, direction) for direction in ('opening', 'closing')]
    return tuple(sorted(set(widths)))


def _require_jaw_sweep(scene, joints, low, high):
    samples = max(2, int(np.ceil((high - low) / .005)) + 1)
    for width in np.linspace(low, high, samples):
        _set_jaw_geometry(scene, width)
        if not scene.reference_is_safe(joints, held=False)[0]:
            raise MotionSafetyError('夹爪开合范围触发工位碰撞预检')


def _jaw_at_gap(jaw, gaps, width, direction):
    if jaw.mode not in JAW_IDLE_MODES:
        return False
    try:
        measured = gaps.gap_from_feedback(jaw.opening_raw, direction)
    except CalibrationError:
        return False
    return abs(measured - width) <= START_GAP_TOLERANCE_M


def release_ppo_jaw_at_table(policy, site, arm, gaps, *, workcell):
    """经用户确认，将夹持高度上停稳的夹爪打开到观察起始夹距。"""
    _require_policy_frames(arm)
    start = arm._motion_snapshot()
    if (start.tcp[2] > site.geometry.grasp_tcp_z_base_m + .001
            or not np.allclose(start.rotation, policy.start_rotation_base, atol=.005, rtol=0)):
        raise MotionSafetyError('原位张开需要停在工位夹持高度和抓取腕姿')
    gripper = RealManGripper(arm, limits=site.gripper)
    jaw = gripper.verify_ready(gripper.read_state())
    if abs(jaw.force_g) > site.gripper.held_force_g[1]:
        raise MotionSafetyError('原位张开前夹爪力读回超出工位限值')
    scene, _ = workcell
    joints = np.deg2rad(start.state.joint_deg)
    xyz, rotation = scene.kinematics.fk(joints)
    if (np.linalg.norm(xyz - scene.base_position - start.tcp) > .001
            or not np.allclose(rotation, start.rotation, atol=.005, rtol=0)):
        raise MotionSafetyError('原位张开时真机位姿与碰撞模型不一致')
    width = policy.config.initial_width
    widths = (*_startup_jaw_widths(jaw, gaps, site), width)
    _require_jaw_sweep(scene, joints, min(widths), max(widths))

    def released(state):
        return abs(state.force_g) < site.gripper.held_force_g[0] and _jaw_at_gap(state, gaps, width, 'opening')

    arm._require_same_start(start, arm._motion_snapshot())
    return gripper.prepare_position(gaps.command_for_gap(width, 'opening'), reached=released)


@dataclass(frozen=True)
class ObservationApproach:
    mode: str
    start: _MotionSnapshot
    jaw: GripperState
    waypoints_deg: tuple[np.ndarray, ...]
    motion: MotionLimits
    edge_is_safe: Callable[[np.ndarray, np.ndarray], bool]
    jaw_widths_m: tuple[float, ...]
    check_jaw_sweep: Callable[[np.ndarray], None]

    def report(self):
        return dict(preparation=self.mode, start_joint_deg=self.start.state.joint_deg.tolist(),
                    start_tcp_base_m=self.start.tcp.tolist(), gripper=asdict(self.jaw),
                    waypoints_joint_deg=[point.tolist() for point in self.waypoints_deg],
                    speed_pct=self.motion.max_speed_pct, max_tcp_speed_m_s=self.motion.max_linear_speed_m_s,
                    workspace_min_m=list(self.motion.workspace_min_m), workspace_max_m=list(self.motion.workspace_max_m))


def plan_ppo_start(policy, site, arm, gaps, *, workcell, motion=None, from_zero=False, resume_zero=False):
    """只读测量当前停点，优先直达，可绕过工位中已建模的障碍。"""
    _require_policy_frames(arm)
    start = arm._motion_snapshot(check_workspace=False)
    if motion is not None:
        motion = replace(motion, max_speed_pct=min(motion.max_speed_pct, 2),
                         max_linear_speed_m_s=min(motion.max_linear_speed_m_s, .10))
    scene, goal = workcell
    joints = np.deg2rad(start.state.joint_deg)
    pos, rotation = scene.kinematics.fk(joints)
    if (np.linalg.norm(pos - scene.base_position - start.tcp) > .001
            or not np.allclose(rotation, start.rotation, atol=.005, rtol=0)):
        raise MotionSafetyError('实际起点与准备路径模型的 FK 不一致')

    goal_deg = np.rad2deg(goal)
    if from_zero and np.max(abs(start.state.joint_deg)) > .05:
        raise MotionSafetyError('指定零位启动时，六轴须停在零位（各轴 ±0.05°）')
    if resume_zero:
        progress = float(start.state.joint_deg @ goal_deg / (goal_deg @ goal_deg))
        if not 0. < progress < 1. or np.max(abs(start.state.joint_deg - progress * goal_deg)) > .05:
            raise MotionSafetyError('指定零位续行时，六轴须停在原插值路径上（各轴偏差 ≤0.05°）')

    jaw = _require_empty_jaw(RealManGripper(arm, limits=site.gripper), site)
    jaw_widths = _startup_jaw_widths(jaw, gaps, site)
    if jaw_widths[-1] > REALMAN_TABLETOP.gripper_measured_open_gap_m:
        raise MotionSafetyError('准备路径的夹爪净距超过现场装配覆盖范围')
    controller_min, controller_max = np.deg2rad((start.joint_low, start.joint_high))
    bounds = scene.kinematics.limits
    low = np.maximum(controller_min, bounds[:, 0] + 1e-8)
    high = np.minimum(controller_max, bounds[:, 1] - 1e-8)
    if np.any(low >= high):
        raise MotionSafetyError('控制器与工位模型的关节范围没有有效交集')

    def edge_is_safe(a, b):
        if any(np.any((q < low) | (q > high)) for q in (a, b)):
            return False
        samples = joint_edge_samples(a, b, policy.config.joint_step)
        if motion is not None:
            for sample in samples:
                tcp = scene.kinematics.fk(sample)[0] - scene.base_position
                if np.any(tcp < motion.workspace_min_m) or np.any(tcp > motion.workspace_max_m):
                    return False
        for width in jaw_widths:
            _set_jaw_geometry(scene, width)
            if any(not scene.reference_is_safe(sample, held=False)[0] for sample in samples):
                return False
        return True

    at_observation = (np.linalg.norm(start.tcp - policy.start_tcp_base_m) <= .001
                      and np.allclose(start.rotation, policy.start_rotation_base, atol=.005, rtol=0))
    if at_observation:
        mode, route = 'already_at_observation', []
    elif from_zero or resume_zero:
        mode, route = ('resumed_zero_joint_path' if resume_zero else 'zero_joint_path'), [goal]
        if not edge_is_safe(joints, goal):
            raise MotionSafetyError('已指定的零位路径未通过当前工位几何预检')
    else:
        mode, route = find_observation_route(joints, goal, low, high, edge_is_safe)
        if mode is None:
            raise MotionSafetyError('未找到经过工位碰撞预检的观察位路径 · '
                                    f'当前关节角 {start.state.joint_deg.tolist()}°')

    def check_jaw_sweep(current):
        width_min = min(jaw_widths[0], policy.config.initial_width)
        width_max = max(jaw_widths[-1], policy.config.initial_width)
        _require_jaw_sweep(scene, current, width_min, width_max)

    check_jaw_sweep(goal if route else joints)
    if motion is None:
        samples = [joints]
        for a, b in zip([joints, *route], route):
            samples.extend(joint_edge_samples(a, b, policy.config.joint_step))
        path_xyz = np.array([scene.kinematics.fk(q)[0] - scene.base_position for q in samples])
        margin = .005
        motion = replace(site.motion, workspace_min_m=path_xyz.min(axis=0) - margin,
                         workspace_max_m=path_xyz.max(axis=0) + margin, max_speed_pct=2,
                         max_linear_speed_m_s=.10, completion_timeout_s=150.)
    return ObservationApproach(mode, start, jaw, tuple(np.rad2deg(q) for q in route), motion,
                               edge_is_safe, jaw_widths, check_jaw_sweep)


def prepare_ppo_start(policy, site, arm, gaps, plan, *, action='prepare_observation', record=None):
    """传统规控到观察位，随后把空爪设置到策略起始开口。"""
    target, wrist = policy.start_tcp_base_m, policy.start_rotation_base
    width = policy.config.initial_width
    gripper = RealManGripper(arm, limits=site.gripper)

    def verify_jaw():
        jaw = _require_empty_jaw(gripper, site)
        if jaw.mode != plan.jaw.mode or abs(jaw.opening_raw - plan.jaw.opening_raw) > 2:
            raise MotionSafetyError('传统启动期间夹爪开口改变')

    def verify_segment(snapshot, target_deg):
        if not plan.edge_is_safe(np.deg2rad(snapshot.state.joint_deg), np.deg2rad(target_deg)):
            raise MotionSafetyError('当前关节段重新预检时触发工位几何保护')

    with arm.motion_limits(plan.motion):
        snapshot = arm._motion_snapshot()
        arm._require_same_start(plan.start, snapshot)
        verify_jaw()
        if plan.waypoints_deg:
            arm.move_joint_path(plan.waypoints_deg, speed_pct=plan.motion.max_speed_pct, action=action,
                                preflight=verify_segment, interlock=verify_jaw, record=record)
        observation = arm._motion_snapshot()
        if (np.linalg.norm(observation.tcp - target) > .001
                or not np.allclose(observation.rotation, wrist, atol=.005, rtol=0)):
            raise MotionSafetyError('传统启动结束时实测 TCP 未达到固定观察位')
        plan.check_jaw_sweep(np.deg2rad(observation.state.joint_deg))
        direction = 'opening' if plan.jaw_widths_m[-1] < width else 'closing'

        def jaw_prepared(jaw):
            if jaw.mode == 6 or abs(jaw.force_g) >= site.gripper.held_force_g[0]:
                raise MotionSafetyError('观察位夹爪准备出现力控停止或异常受力')
            return _jaw_at_gap(jaw, gaps, width, direction)

        jaw = gripper.prepare_position(gaps.command_for_gap(width, direction), reached=jaw_prepared)
        if (not jaw_prepared(jaw)
                or abs(gaps.gap_from_feedback(jaw.opening_raw, 'closing') - width) > START_GAP_TOLERANCE_M):
            raise MotionSafetyError('观察位夹距停点未匹配策略的初始米制开口')
    return dict(status='ppo_start_prepared', tcp_base_m=observation.tcp.tolist(),
                joints_deg=observation.state.joint_deg.tolist(), preparation=plan.mode, gripper=asdict(jaw),
                gripper_width_m=gaps.gap_from_feedback(jaw.opening_raw, 'closing'))
