"""纯 PPO 抓取回合和 RealMan 执行交接。"""

from dataclasses import asdict, replace
from time import monotonic, sleep

import numpy as np

from ..hardware import HardwareTimeout
from ..hardware.realman import RealManGripper
from ..hardware.safety import MotionLimits, MotionSafetyError
from ..simulation.devices.mujoco_gripper import MAX_WIDTH, SIGNS, width_to_angle
from ..simulation.motion.kinematics import rotation_vector
from ..simulation.physics.model import initialize
from ..simulation.runtime.observation_startup import observation_solution
from ..simulation.runtime.tabletop import TabletopRuntime
from ..tasks.grasp.tabletop_policy_io import VisualPolicyProprioception
from ..utils.geometry import euler_angles
from .calibration import CalibrationError
from .ppo_preflight import _require_policy_frames, assess_policy_target, capture_policy_target, require_policy_camera
from .real_grasp import check_tcp_path


# 与现有实时查询窗和 50 ms 策略时钟同域，允许主机轮询抖动。
LIVE_CYCLE_TOLERANCE_S = .020
LIVE_MAX_SKIPPED_CYCLES = 2
COLLISION_STAGE_CHECK_PERIOD_S = .25
START_GAP_TOLERANCE_M = .001
JAW_POSITION_TOLERANCE_M = .0005
JAW_IDLE_MODES = (2, 3)


class _MissedFeedback(HardwareTimeout):
    """当前节拍已无有效配对样本，允许有限地补采。"""


def _empty_workcell(config):
    scene = TabletopRuntime(config)
    scene.data = initialize(scene.model)
    # 台面及臂爪几何来自实测装配。场景中的虚拟方块不参与路径保护。
    scene.data.qpos[scene.object_qadr:scene.object_qadr + 2] = (10., 10.)
    return scene


def _preparation_workcell(policy, site):
    scene = _empty_workcell(policy.config)
    table_z = scene.table_height - scene.base_position[2]
    if not np.isclose(table_z, site.geometry.table_z_base_m, atol=.001, rtol=0):
        raise MotionSafetyError('准备路径的模型台面高度与现场基准不符')
    for name, sign in SIGNS.items():
        address = int(scene.model.joint(name).qposadr[0])
        scene.data.qpos[address] = sign * width_to_angle(policy.config.initial_width)
    return scene


def ppo_zero_approach(policy, site):
    """复用零位启动的关节路径。范围只用于传统启动阶段。"""
    scene = _preparation_workcell(policy, site)
    joints_rad, _ = observation_solution(scene)
    samples = int(np.ceil(np.max(abs(joints_rad)) / policy.config.joint_step)) + 1
    tcp_path = np.array([scene.kinematics.fk(fraction * joints_rad)[0] - scene.base_position
                         for fraction in np.linspace(0., 1., samples)])
    # 余量覆盖读回量化和低速跟踪。PPO 仍使用现场观察和低位抓取两个原范围。
    margin = .005
    motion = replace(site.motion, workspace_min_m=tcp_path.min(axis=0) - margin,
                     workspace_max_m=tcp_path.max(axis=0) + margin, max_speed_pct=2,
                     max_linear_speed_m_s=.10, completion_timeout_s=150.)
    return motion, np.rad2deg(joints_rad), scene


def prepare_ppo_start(policy, site, motion, arm, gaps, *, zero_approach=None, resume_zero=False):
    """由操作员确认空爪设置及低速回观察位，再交给原 PPO 入口。"""
    _require_policy_frames(arm)
    target, wrist = policy.start_tcp_base_m, policy.start_rotation_base
    width = policy.config.initial_width
    command = gaps.command_for_gap(width, 'closing')
    scene = _preparation_workcell(policy, site) if zero_approach is None else zero_approach[2]
    gripper = RealManGripper(arm, limits=site.gripper)

    def jaw_prepared(jaw):
        if jaw.mode == 6 or abs(jaw.force_g) > site.gripper.held_force_g[1]:
            raise MotionSafetyError('观察位准备需要空爪，夹爪出现力控停止或力超限')
        if jaw.mode not in JAW_IDLE_MODES:
            return False
        try:
            measured = gaps.gap_from_feedback(jaw.opening_raw, 'closing')
        except CalibrationError:
            return False
        return abs(measured - width) <= START_GAP_TOLERANCE_M

    def verify_jaw():
        if not jaw_prepared(gripper.verify_ready(gripper.read_state())):
            raise MotionSafetyError('准备运动期间夹距未停稳或超出初始范围')

    def verify_approach():
        state = arm.check_motion_ready()
        pose = state.T_base_flange @ motion.T_flange_tcp
        if np.linalg.norm(rotation_vector(wrist, pose[:3, :3])) > np.deg2rad(10.):
            raise MotionSafetyError('当前腕姿偏差超过准备路径允许的 10°')
        check_tcp_path(state, motion, [target], joint_bounds_deg=arm.read_joint_bounds(),
                       target_rotation=wrist, scene=scene)

    def verify_zero_approach(snapshot, target_deg):
        joint_deg = snapshot.state.joint_deg
        if resume_zero:
            progress = (joint_deg @ target_deg) / (target_deg @ target_deg)
            if not 0. < progress < 1. or np.max(abs(joint_deg - progress * target_deg)) > .05:
                raise MotionSafetyError('续行需要停在已预检的零位至观察位关节路径上（各轴偏差 ≤0.05°）')
        elif np.max(abs(joint_deg)) > .05:
            raise MotionSafetyError('六轴须停在零位（各轴 ±0.05°）')
        if np.any((target_deg < snapshot.joint_low) | (target_deg > snapshot.joint_high)):
            raise MotionSafetyError('预设观察位超出实机关节限位')
        start_rad = np.deg2rad(joint_deg)
        position, rotation = scene.kinematics.fk(start_rad)
        if (np.linalg.norm(position - scene.base_position - snapshot.tcp) > .001
                or not np.allclose(rotation, snapshot.rotation, atol=.005, rtol=0)):
            raise MotionSafetyError('实机零位与预检模型的 FK 不一致')
        if not scene.path_is_safe(start_rad, np.deg2rad(target_deg)):
            raise MotionSafetyError('实测零位至观察位的关节路径触发工位几何保护')

    if zero_approach is None:
        preparation = 'nearby_linear_path'
        verify_approach()
        gripper.prepare_position(command, reached=jaw_prepared)
        state = arm.move_linear_tcp(target, speed_pct=site.geometry.speed_pct, action='prepare_pose',
                                    preflight=verify_approach, interlock=verify_jaw,
                                    position_tolerance_m=.00075, target_rpy_rad=euler_angles(wrist))
    else:
        preparation = 'resumed_zero_joint_path' if resume_zero else 'zero_joint_path'
        action = 'resume_zero' if resume_zero else 'prepare_zero'
        target_deg = zero_approach[1]
        verify_zero_approach(arm._motion_snapshot(), target_deg)
        gripper.prepare_position(command, reached=jaw_prepared)
        state = arm.move_joints(target_deg, speed_pct=motion.max_speed_pct, action=action,
                                preflight=verify_zero_approach, interlock=verify_jaw)
    jaw = gripper.verify_ready(gripper.read_state())
    if not jaw_prepared(jaw):
        raise MotionSafetyError('到达观察位后夹距未停稳或超出初始范围')
    tcp = state.T_base_flange @ motion.T_flange_tcp
    if (np.linalg.norm(tcp[:3, 3] - target) > .001
            or not np.allclose(tcp[:3, :3], wrist, atol=.005, rtol=0)):
        raise MotionSafetyError('传统启动结束时实测 TCP 未达到固定观察位')
    return dict(status='ppo_start_prepared', tcp_base_m=tcp[:3, 3].tolist(), joints_deg=state.joint_deg.tolist(),
                preparation=preparation,
                gripper=asdict(jaw), gripper_width_m=gaps.gap_from_feedback(jaw.opening_raw, 'closing'))


def combined_ppo_site(site, observation_site):
    """提供臂接口所需的外包范围。执行仍逐段检查两个原始范围。"""
    low, high = site.motion, observation_site.motion
    if not np.isclose(site.geometry.table_z_base_m, observation_site.geometry.table_z_base_m, atol=.001, rtol=0):
        raise MotionSafetyError('观察与夹持配置须使用同一现场桌面基准')
    lower = np.minimum(low.workspace_min_m, high.workspace_min_m)
    upper = np.maximum(low.workspace_max_m, high.workspace_max_m)
    common_low = np.maximum(low.workspace_min_m, high.workspace_min_m)
    common_high = np.minimum(low.workspace_max_m, high.workspace_max_m)
    if np.any(common_low >= common_high):
        raise MotionSafetyError('观察与夹持工作空间需要有共同范围')
    motion = replace(low, workspace_min_m=lower, workspace_max_m=upper,
                     max_speed_pct=min(low.max_speed_pct, high.max_speed_pct),
                     max_linear_speed_m_s=min(low.max_linear_speed_m_s, high.max_linear_speed_m_s),
                     max_step_m=min(low.max_step_m, high.max_step_m),
                     completion_timeout_s=min(low.completion_timeout_s, high.completion_timeout_s),
                     max_path_error_m=min(low.max_path_error_m, high.max_path_error_m))
    return replace(site, motion=motion)


def execute_ppo_grasp(policy, transport, limits, confirm):
    """执行人工批准的一次有界回合。

    transport 的 check_ready 返回已经核验的设备快照。capture_confirmed_start
    核对确认期间状态并采集新鲜起始帧、米制本体量和腕姿。advance_policy_cycle
    对单个 PPO 请求做关节、碰撞、回执与时序保护，返回下一周期的真实本体量。
    stop_and_hold 停止新的运动请求并维持经核对的持物状态。实际传输须先完成现场验收。
    """
    if not isinstance(limits, MotionLimits):
        raise MotionSafetyError('PPO 抓取需要现场运动限值')
    if not callable(confirm):
        raise MotionSafetyError('PPO 抓取需要人工确认')
    if not np.allclose(limits.T_flange_tcp, policy.calibration.T_flange_tcp, atol=1e-6, rtol=0):
        raise MotionSafetyError('现场 TCP 与策略保存的标定不一致')
    policy.reset()
    snapshot = transport.check_ready(limits)
    details = dict(snapshot, checkpoint_sha256=policy.checkpoint_sha256,
                   control_period_s=policy.config.control_period, max_policy_steps=policy.config.max_steps,
                   max_policy_duration_s=policy.config.control_period*policy.config.max_steps,
                   workspace_min_m=list(limits.workspace_min_m), workspace_max_m=list(limits.workspace_max_m),
                   max_tcp_speed_m_s=limits.max_linear_speed_m_s)
    if confirm('ppo_grasp', details) is not True:
        raise MotionSafetyError('PPO 抓取回合未获人工确认')
    frame, sample, rotation = transport.capture_confirmed_start(snapshot)
    attempted = False
    try:
        _guard_sample(sample, limits)
        decision = policy.start(frame, sample, tcp_rotation_base=rotation)
        while decision['status'] == 'policy_request':
            limits.require_segment(sample.tcp_reference_base_m, decision['sim_envelope_ik_candidate_base_m'])
            # 下发异常也可能已经运动。进入该调用前就记录需要止停。
            attempted = True
            sample = transport.advance_policy_cycle(
                cycle=decision['cycle'], scheduled_s=decision['scheduled_s'],
                normalized_action=decision['action'],
                tcp_candidate_base_m=decision['sim_envelope_ik_candidate_base_m'],
                jaw_target_m=decision['jaw_target_m'])
            _guard_sample(sample, limits)
            decision = policy.step(sample)
    except BaseException as exc:
        if attempted:
            try:
                transport.stop_and_hold('ppo_fault')
            except Exception as stop_error:
                raise MotionSafetyError(f'PPO 故障 · {exc or type(exc).__name__} · {stop_error}') from exc
        raise
    if attempted:
        transport.stop_and_hold(decision['status'])
    # 本体估计仅结束策略回合，实物成功由独立验收记录。
    return {**decision, 'motion_sent': attempted}


def _guard_sample(sample, limits):
    if not isinstance(sample, VisualPolicyProprioception):
        raise MotionSafetyError('PPO 执行需要实测本体状态')
    limits.require_in_workspace(sample.tcp_base_m, '实测 TCP')
    limits.require_in_workspace(sample.tcp_reference_base_m, '已接受 TCP 参考')
    if np.linalg.norm(sample.tcp_velocity_base_m_s) > limits.max_linear_speed_m_s:
        raise MotionSafetyError('实测 TCP 线速度超出现场限值')


class RealManPPOTransport:
    """用同一 SDK 连接执行有界的直线目标和 EG2 位置指令。"""

    def __init__(self, policy, site, arm, camera, gaps, *, warm_up, workspace_regions=None):
        self.policy = policy
        self.site = site
        self.arm = arm
        self.camera = camera
        self.gaps = gaps
        self.warm_up = warm_up
        self._regions = workspace_regions or (site.motion,)
        self.gripper = RealManGripper(arm, limits=site.gripper)
        self._scene = _empty_workcell(policy.config)
        self._finger_qadr = [int(self._scene.model.joint(name).qposadr[0]) for name in SIGNS]
        self._finger_signs = np.array(list(SIGNS.values()))
        self._period = policy.config.control_period
        self._cycle_timeout_ms = min(arm.timeout_ms, round(self._period * 1000))
        self._jaw_read_timeout_ms = min(arm.timeout_ms, round((self._period + LIVE_CYCLE_TOLERANCE_S) * 1000))
        self._jaw_read_needs_confirmation = False
        self._joint_step = policy.config.joint_step
        self._tcp_step = min(site.motion.max_step_m, site.motion.max_linear_speed_m_s * self._period,
                             policy.config.tcp_request_speed_limit_m_s * self._period)
        self._arm_sent = self._jaw_sent = self._stopped = False
        self._pending = None
        self._jaw_sent_at = None
        self._arm_command_latency_s = self._jaw_command_latency_s = 0.
        self._cycle = 0
        self.skipped_feedback_cycles = 0
        self.reach_arrival = None

    @property
    def motion_sent(self):
        return self._arm_sent or self._jaw_sent

    @staticmethod
    def _region_contains(region, point):
        return np.all(point >= region.workspace_min_m) and np.all(point <= region.workspace_max_m)

    def _require_site_point(self, point, label):
        xyz = self.site.motion.require_in_workspace(point, label)
        if not any(self._region_contains(region, xyz) for region in self._regions):
            raise MotionSafetyError(f'{label}超出现场批准的工作空间 · {xyz.tolist()}')
        return xyz

    def _read_jaw(self):
        jaw = self.gripper.verify_ready(self.gripper.read_state())
        if abs(jaw.force_g) > self.site.gripper.held_force_g[1]:
            raise MotionSafetyError(f'夹爪力读回超出现场范围 · {jaw.force_g} g')
        return jaw

    def _read_start_jaw(self):
        try:
            return self._read_jaw()
        except HardwareTimeout:
            # 此处尚未下发动作。丢弃超时后的第一个成功回包，再核对状态。
            self._read_jaw()
            return self._read_jaw()

    def _read_cycle_jaw(self):
        self.arm._set_receive_timeout(self._jaw_read_timeout_ms)
        try:
            jaw = self._read_jaw()
        except HardwareTimeout as exc:
            self._jaw_read_needs_confirmation = True
            raise _MissedFeedback(f'夹爪状态查询缺测（等待 {self._jaw_read_timeout_ms} ms） · {exc}') from exc
        finally:
            self.arm._set_receive_timeout(self._cycle_timeout_ms)
        if self._jaw_read_needs_confirmation:
            # 第一个成功回包可能来自超时的查询。下一节拍重新配对。
            self._jaw_read_needs_confirmation = False
            raise _MissedFeedback('夹爪状态查询已恢复回包，等待下一节拍复核')
        return jaw

    def _initial_jaw_width(self, jaw):
        width = self.gaps.gap_from_feedback(jaw.opening_raw, 'closing')
        initial = self.policy.config.initial_width
        if jaw.mode not in JAW_IDLE_MODES or abs(width - initial) > START_GAP_TOLERANCE_M:
            raise MotionSafetyError(f'在观察位须以位置模式停稳于 {initial * 1000:g} mm 开口')
        return width

    def _require_initial_jaw_still(self, jaw, stage):
        width = self._initial_jaw_width(jaw)
        if abs(width - self._jaw_start_width_m) > JAW_POSITION_TOLERANCE_M:
            raise MotionSafetyError(f'{stage}夹距变化超过 0.5 mm · 确认前 {self._jaw_start_width_m * 1000:.3f} mm，'
                                    f'当前 {width * 1000:.3f} mm')

    def _require_observation_pose(self, tcp, rotation):
        policy = self.policy
        if (np.linalg.norm(tcp - policy.start_tcp_base_m) > .001
                or not np.allclose(rotation, policy.start_rotation_base, atol=.005, rtol=0)):
            current_mm = np.round(1000 * tcp, 3).tolist()
            target_mm = np.round(1000 * policy.start_tcp_base_m, 3).tolist()
            raise MotionSafetyError(f'请先在示教器停到固定俯视观察位 · 当前 Base/Grip_plus TCP {current_mm} mm，'
                                    f'目标 {target_mm} mm，要求固定俯视腕姿')

    def check_ready(self, limits):
        self.arm._require_motion_enabled()
        require_policy_camera(self.camera)
        frames = _require_policy_frames(self.arm)
        actual = self.arm.read_state().T_base_flange @ limits.T_flange_tcp
        self._require_observation_pose(actual[:3, 3], actual[:3, :3])
        self._start = self.arm._motion_snapshot()
        self._require_observation_pose(self._start.tcp, self._start.rotation)
        self._require_site_point(self._start.tcp, '实测观察位')
        self._collision_stage = self._start.collision_stage
        self._controller_speed = self.arm.read_max_line_speed()
        limits.require_speed(self.site.geometry.speed_pct, self._controller_speed)
        table_z = self._scene.table_height - self._scene.base_position[2]
        if not np.isclose(table_z, self.site.geometry.table_z_base_m, atol=.001, rtol=0):
            raise MotionSafetyError('现场台面高度与用于碰撞预检的实测装配不符')
        jaw = self._read_start_jaw()
        self._jaw_start_width_m = self._initial_jaw_width(jaw)
        self.warm_up(self.camera)
        return dict(controller=self.arm.identity, frames=frames, collision_stage=self._collision_stage,
                    measured_tcp_base_m=self._start.tcp.tolist(), max_tcp_step_m=self._tcp_step,
                    gripper=asdict(jaw), gripper_width_m=self._jaw_start_width_m,
                    gripper_calibration=str(self.gaps.path),
                    gripper_opening_uses_closing_curve=self.gaps.opening_uses_closing,
                    max_gripper_feedback_force_g=self.site.gripper.held_force_g[1],
                    arm_speed_pct=self.site.geometry.speed_pct,
                    workspace_regions_m=[dict(min=list(region.workspace_min_m), max=list(region.workspace_max_m))
                                         for region in self._regions])

    def capture_confirmed_start(self, snapshot):
        _require_policy_frames(self.arm)
        live = self.arm._motion_snapshot()
        self.arm._require_same_start(self._start, live)
        if (live.collision_stage != snapshot['collision_stage']
                or self.arm.read_max_line_speed() != self._controller_speed
                or any(not np.array_equal(getattr(self._start, name), getattr(live, name))
                       for name in ('joint_low', 'joint_high'))):
            raise MotionSafetyError('人工确认期间控制器保护设置变化')
        self._collision_checked_s = live.state.request_end_s
        self._require_initial_jaw_still(self._read_start_jaw(), '人工确认期间')
        policy, limits = self.policy, self.site.motion
        # 视觉检查和策略共享最后一帧的检测，避免在同一新鲜度窗口内重复检测。
        estimate, tracker = capture_policy_target(policy.config, self.site, policy.calibration, self.arm, self.camera,
                                                  tracker=policy.interface.tracker)
        observation = estimate.last_observation
        if observation is None or observation.tracking is None or observation.yaw_rad is None:
            raise MotionSafetyError('最后一帧缺少有效的实时检测或方块方向')
        policy.prepare_start_frame(observation.sample.to_frame(observation.T_base_color), reuse_detection=True)
        self._jaw_raw = None
        self._jaw_reference = policy.config.initial_width
        self._jaw_command_direction = 'closing'
        self._tcp_reference = live.tcp.copy()
        self._last_arm = self._last_jaw = None
        self._check_collision_stage()
        self.arm._set_receive_timeout(self._cycle_timeout_ms)
        for attempt in range(LIVE_MAX_SKIPPED_CYCLES + 1):
            try:
                sample, rotation = self._read_sample(ik_fraction=1.)
                break
            except _MissedFeedback as exc:
                if attempt == LIVE_MAX_SKIPPED_CYCLES:
                    raise HardwareTimeout(f'PPO 起始臂爪反馈连续缺测 · {exc}') from exc
        self._jaw_command_width_m = sample.gripper_width_m
        current = replace(live, state=self._last_arm, tcp=sample.tcp_base_m, rotation=rotation)
        self.arm._require_same_start(live, current)
        self._require_initial_jaw_still(self._last_jaw, '起始帧采集期间')
        tcp = self._last_arm.T_base_flange @ limits.T_flange_tcp
        report = assess_policy_target(policy, self.site, policy.calibration, tcp, estimate, tracker)
        if report['start_rejections']:
            center_mm = (np.asarray(report['final_cube_center_base_m']) * 1000).round(2).tolist()
            raise MotionSafetyError('固定俯视起始帧未通过 · ' + ' · '.join(report['start_rejections'])
                                    + f' · Base 方块中心 {center_mm} mm')
        x, y = report['final_cube_center_base_m'][:2]
        grip_z = self.site.geometry.grasp_tcp_z_base_m
        self._require_site_point((x, y, grip_z), '方块处夹持范围')
        self._require_site_point((x, y, grip_z + policy.config.lift_height), '策略抬升范围')
        self._initial_cube_center = np.asarray(report['final_cube_center_base_m'])
        yaw = np.deg2rad(report['stationary_batch']['gripper_edge_error_deg_by_tcp_axis'][
            self.site.geometry.closing_axis_tcp])
        self._cube_span_m = policy.calibration.cube_edge_m * (np.cos(yaw) + np.sin(yaw))
        self._tcp_reference = sample.tcp_base_m.copy()
        sample = replace(sample, tcp_reference_base_m=self._tcp_reference)
        self._epoch_s = sample.timestamp_s
        return None, sample, rotation

    def _jaw_stop_confirmed(self, jaw):
        if jaw.mode in (4, 5):
            return False
        if self._jaw_sent_at is None:
            return True
        before = self._jaw_before_command
        # SDK 可能在新指令回执后继续返回上一个已停稳位置。
        moved = abs(jaw.opening_raw - before.opening_raw) >= 2
        if jaw.mode == 6:
            return self._jaw_command_direction == 'closing' and (moved or before.mode != 6)
        width = self.gaps.gap_from_feedback(jaw.opening_raw, self._jaw_command_direction)
        return moved and abs(width - self._jaw_command_width_m) <= JAW_POSITION_TOLERANCE_M

    def _read_sample(self, *, ik_fraction, release_s=None):
        state = self.arm.read_state()
        tcp, rotation = self.arm._check_motion_state(state, self._start.joint_low, self._start.joint_high,
                                                    self._start.controller_tool)
        self._require_site_point(tcp, '实测 TCP')
        if not np.allclose(rotation, self._start.rotation, atol=.005, rtol=0):
            raise MotionSafetyError('PPO 执行中检测到腕姿变化')
        tcp_velocity = np.zeros(3)
        if self._last_arm is not None:
            dt_arm = state.timestamp_s - self._last_arm.timestamp_s
            if dt_arm <= 0:
                raise HardwareTimeout('机械臂回读时间倒序')
            joint_delta_deg = np.max(abs(state.joint_deg - self._last_arm.joint_deg))
            if np.deg2rad(joint_delta_deg) > self._joint_step * dt_arm / self._period + np.deg2rad(.001):
                raise MotionSafetyError('PPO 执行中实测关节步长超限')
            last_tcp = self._last_arm.T_base_flange @ self.site.motion.T_flange_tcp
            tcp_velocity = (tcp - last_tcp[:3, 3]) / dt_arm
            if np.linalg.norm(tcp_velocity) > self.site.motion.max_linear_speed_m_s:
                raise MotionSafetyError('实测 TCP 线速度超出现场限值')
        jaw_started = monotonic()
        if jaw_started - state.request_start_s >= self._period:
            raise _MissedFeedback(f'臂爪同周期回读超时 · 臂读回已用 '
                                  f'{(jaw_started - state.request_start_s) * 1000:.1f} ms'
                                  f'（整周期 {self._period * 1000:g} ms）')
        jaw = self._read_cycle_jaw()
        received = monotonic()
        direction = {4: 'closing', 5: 'opening', 6: 'closing'}.get(jaw.mode, self._jaw_command_direction)
        width = self.gaps.gap_from_feedback(jaw.opening_raw, direction)
        if width > MAX_WIDTH:
            raise MotionSafetyError('实测夹距超出策略装配覆盖范围')
        moving = jaw.mode in (4, 5)
        if self._jaw_sent_at is not None:
            if self._jaw_stop_confirmed(jaw):
                self._jaw_sent_at = None
            elif jaw.timestamp_s - self._jaw_sent_at >= self.site.gripper.completion_timeout_s:
                raise HardwareTimeout('夹爪位置指令未确认到位或力控停止')
        elif moving:
            raise MotionSafetyError('检测到 PPO 会话以外的夹爪运动')
        width_velocity = 0.
        if self._last_jaw is not None:
            dt_jaw = jaw.timestamp_s - self._last_jaw.timestamp_s
            if dt_jaw <= 0:
                raise HardwareTimeout('夹爪回读时间倒序')
            last_width = self.gaps.gap_from_feedback(self._last_jaw.opening_raw, direction)
            width_velocity = (width - last_width) / dt_jaw
        pair_span = received - state.request_start_s
        skew = jaw.timestamp_s - state.timestamp_s
        if skew < 0.:
            raise HardwareTimeout('臂爪回读时间倒序')
        if pair_span > self._period or skew > self._period / 2:
            raise _MissedFeedback(f'臂爪同周期回读超时 · 臂 {(jaw_started - state.request_start_s) * 1000:.1f} ms，'
                                  f'爪 {(received - jaw_started) * 1000:.1f} ms，'
                                  f'总计 {pair_span * 1000:.1f}/{self._period * 1000:g} ms，'
                                  f'中点时间差 {skew * 1000:.1f}/{self._period * 500:g} ms')
        ready_s = monotonic()
        if release_s is not None and ready_s < release_s:
            sleep(release_s - ready_s)
        stamp = monotonic()
        if release_s is not None and stamp - release_s > LIVE_CYCLE_TOLERANCE_S:
            raise _MissedFeedback('PPO 本体样本晚到 '
                                  f'{(stamp - release_s) * 1000:.1f} ms（限值 {LIVE_CYCLE_TOLERANCE_S * 1000:g} ms）'
                                  f' · 周期开始后 {(state.request_start_s - release_s + self._period) * 1000:.1f} ms '
                                  f'开始回读，臂爪耗时 {pair_span * 1000:.1f} ms')
        if stamp - state.request_start_s > self._period:
            raise _MissedFeedback(f'PPO 本体样本发布时年龄 {(stamp - state.request_start_s) * 1000:.1f} ms'
                                  f'（限值 {self._period * 1000:g} ms）')
        self._pair_latency_s = ready_s - state.request_start_s
        self._jaw_read_latency_s = received - jaw_started
        self._last_arm, self._last_jaw = state, jaw
        self._width_m = width
        return VisualPolicyProprioception(stamp, tcp, tcp_velocity, width, width_velocity,
                                          self._jaw_reference, self._tcp_reference, ik_fraction), rotation

    def _check_collision_stage(self):
        if monotonic() - self._collision_checked_s < COLLISION_STAGE_CHECK_PERIOD_S:
            return
        if self.arm.read_collision_stage() != self._collision_stage:
            raise MotionSafetyError('PPO 碰撞保护等级变化')
        self._collision_checked_s = monotonic()

    def _check_pending_arm(self, actual):
        self._check_collision_stage()
        trajectory = self.arm._trajectory()
        if trajectory not in (0, 2) or (self._pending is None and trajectory):
            raise MotionSafetyError('出现 PPO 会话以外的控制器轨迹')
        if self._pending is None:
            return
        start, target, _, began = self._pending
        delta = target - start
        closest = start + delta * np.clip((actual - start) @ delta / (delta @ delta), 0., 1.)
        if np.linalg.norm(actual - closest) > self.site.motion.max_path_error_m:
            raise MotionSafetyError('实测 TCP 偏离 PPO 直线段')
        if trajectory == 0 and np.linalg.norm(actual - target) <= .0001:
            self._pending = None
        elif monotonic() - began >= self.site.motion.completion_timeout_s:
            raise HardwareTimeout('PPO 直线段到位超时')

    def _jaw_command(self, requested_width):
        if not np.isfinite(requested_width):
            raise MotionSafetyError('PPO 夹距不是有限米值')
        margin = self.policy.config.jaw_margin
        if not margin <= requested_width <= MAX_WIDTH - margin:
            raise MotionSafetyError('PPO 夹距超出检查点开口范围')
        if self._jaw_sent_at is not None:
            return None, self._jaw_command_width_m, self._jaw_command_direction
        # 连续参考保留策略增量。硬件只接收相对实测开口的一小段位置目标。
        delta_limit = self.policy.config.jaw_delta_scale
        target = float(np.clip(requested_width, self._width_m - delta_limit, self._width_m + delta_limit))
        target = float(np.clip(target, margin, MAX_WIDTH - margin))
        direction = 'opening' if target > self._width_m else 'closing'
        raw = self.gaps.command_for_gap(target, direction)
        applied = self.gaps.gap_from_command(raw, direction)
        change_m = abs(applied - self._width_m)
        if change_m > delta_limit + .00015:
            raise MotionSafetyError('量化夹距超出现场行程或单周期位移限制')
        force_stopped = self._last_jaw.mode == 6 and direction == 'closing'
        if raw == self._jaw_raw or change_m <= JAW_POSITION_TOLERANCE_M or force_stopped:
            return None, self._jaw_command_width_m, direction
        return raw, applied, direction

    def _guard_geometry(self, start, target, jaw_width_m):
        for gap in (self._width_m, (self._width_m + jaw_width_m) / 2, jaw_width_m):
            self._scene.data.qpos[self._finger_qadr] = self._finger_signs * width_to_angle(gap)
            for joint in (start, (start + target) / 2, target):
                safe, reason = self._scene.reference_is_safe(joint, held=False)
                if not safe:
                    raise MotionSafetyError(f'臂爪路径触发实测工位几何保护 · {reason}')

    def _linear_target(self, actual, candidate, jaw_width):
        kin = self._scene.kinematics
        joints = np.deg2rad(self._last_arm.joint_deg)
        base = self._scene.base_position
        p, r = kin.fk(joints)
        if (np.linalg.norm(p - base - actual) > .001
                or not np.allclose(r, self._start.rotation, atol=.005, rtol=0)):
            raise MotionSafetyError('真机 TCP 与路径预检模型的 FK 不一致')
        lower, upper = np.deg2rad((self._start.joint_low, self._start.joint_high))
        if self._pending is not None:
            self._guard_geometry(joints, self._pending[2], jaw_width)
            return None, None, 0.
        delta = candidate - self._tcp_reference
        if np.linalg.norm(delta) < 1e-6:
            self._guard_geometry(joints, joints, jaw_width)
            return None, None, 1.
        for index in range(5):
            fraction = .5 ** index
            target = self._tcp_reference + fraction * delta
            if np.linalg.norm(target - actual) > self._tcp_step:
                continue
            if not any(self._region_contains(region, actual) and self._region_contains(region, target)
                       for region in self._regions):
                continue
            self.site.motion.require_segment(actual, target)
            if np.linalg.norm(target - actual) < 1e-6:
                self._guard_geometry(joints, joints, jaw_width)
                return None, None, 0.
            solved = kin.solve_ik(target + base, joints, self._start.rotation,
                                  max_iterations=20, max_step=.02, position_tolerance=2e-6)
            if (solved.success and np.max(abs(solved.q - joints)) <= self._joint_step
                    and np.all((lower <= solved.q) & (solved.q <= upper))):
                self._guard_geometry(joints, solved.q, jaw_width)
                return target, solved.q, fraction
        raise MotionSafetyError('PPO TCP 候选超出本周期直线与关节限界或没有有效逆解')

    @staticmethod
    def _command_fits_cycle(deadline, read_lead_s, command_latency_s):
        expected_ack = monotonic() + command_latency_s
        return expected_ack < deadline and expected_ack + read_lead_s < deadline + LIVE_CYCLE_TOLERANCE_S

    def _read_next_feedback(self, read_lead_s, fraction):
        last_slot = min(self._cycle + 1 + self.policy.max_skipped_cycles, self.policy.config.max_steps)
        for slot in range(self._cycle + 1, last_slot + 1):
            skipped = slot - self._cycle - 1
            release = self._epoch_s + slot * self._period
            if skipped:
                self._check_collision_stage()
            try:
                now = monotonic()
                if now >= release + LIVE_CYCLE_TOLERANCE_S:
                    raise _MissedFeedback(f'回读开始前已错过 {release:.6f} s 的发布窗口')
                if now < release - read_lead_s:
                    sleep(release - read_lead_s - now)
                sample, _ = self._read_sample(ik_fraction=0. if skipped else fraction, release_s=release)
            except _MissedFeedback as exc:
                if slot == last_slot:
                    raise HardwareTimeout(f'PPO 第 {slot} 周期反馈连续缺测 · {exc}') from exc
                continue
            self._cycle = slot
            self.skipped_feedback_cycles += skipped
            return sample
        raise HardwareTimeout('PPO 已达到回合时限')

    def advance_policy_cycle(self, *, cycle, scheduled_s, normalized_action, tcp_candidate_base_m, jaw_target_m):
        self.arm._require_motion_enabled()
        if self._stopped or cycle != self._cycle or abs(scheduled_s - (self._epoch_s + cycle*self._period)) > 1e-8:
            raise MotionSafetyError('PPO 周期不连续')
        deadline = self._epoch_s + (cycle + 1) * self._period
        _require_cycle_time(deadline)
        actual = (self._last_arm.T_base_flange @ self.site.motion.T_flange_tcp)[:3, 3]
        candidate = self._require_site_point(tcp_candidate_base_m, 'PPO TCP 候选')
        self._check_pending_arm(actual)
        raw, applied_width, direction = self._jaw_command(jaw_target_m)
        target, joints, fraction = self._linear_target(actual, candidate, applied_width)
        # 晚到的样本会缩短下一槽的下发时间。优先给下一对读回留出通信时间。
        read_lead_s = max(self._pair_latency_s, self._period * .75)
        arm_latency_s = max(self._arm_command_latency_s,
                            self._last_arm.request_end_s - self._last_arm.request_start_s)
        if target is not None and self._command_fits_cycle(deadline, read_lead_s, arm_latency_s):
            pose = self._start.state.controller_pose_m_rad.copy()
            pose[:3] = target  # 已复核 Base / Grip_plus。
            sent_at = monotonic()
            self._pending = actual, target, joints, sent_at
            self._arm_sent = True
            self.arm._send_linear_pose(pose, self.site.geometry.speed_pct)
            self._arm_command_latency_s = monotonic() - sent_at
            self._tcp_reference = target
        elif target is not None:
            fraction = 0.
        jaw_latency_s = max(self._jaw_command_latency_s, self._jaw_read_latency_s)
        if raw is not None and self._command_fits_cycle(deadline, read_lead_s, jaw_latency_s):
            self._jaw_sent = True
            self._jaw_before_command = self._last_jaw
            self._jaw_sent_at = monotonic()
            self._jaw_raw = raw
            self._jaw_command_width_m = applied_width
            self._jaw_command_direction = direction
            self.gripper._send_position(raw)
            self._jaw_command_latency_s = monotonic() - self._jaw_sent_at
        self._jaw_reference = jaw_target_m
        sample = self._read_next_feedback(read_lead_s, fraction)
        if self.reach_arrival is None and self._last_jaw.mode != 6 and sample.gripper_width_m > self._cube_span_m:
            xy_error = float(np.linalg.norm(sample.tcp_base_m[:2] - self._initial_cube_center[:2]))
            above_grasp = float(sample.tcp_base_m[2] - self.site.geometry.grasp_tcp_z_base_m)
            if xy_error <= self.site.geometry.max_target_shift_m and above_grasp >= 0:
                self.reach_arrival = dict(cycle=self._cycle, measured_tcp_base_m=sample.tcp_base_m.tolist(),
                                          cube_center_base_m=self._initial_cube_center.tolist(),
                                          xy_error_m=xy_error, above_grasp_m=above_grasp,
                                          gripper_width_m=sample.gripper_width_m)
        return sample

    def stop_and_hold(self, reason):
        self._stopped = True
        errors = []
        try:
            self.arm._set_receive_timeout(min(self.arm.timeout_ms, 500))
        except Exception as exc:
            errors.append(str(exc))
        if self._arm_sent and (self._pending is not None or reason == 'ppo_fault'):
            try:
                self.arm.stop_motion()
            except Exception as exc:
                errors.append(str(exc))
        if self._jaw_sent:
            try:
                # 内置位置调用只有有界目标。停止下发，核对最后一个目标已停止开合。
                deadline = monotonic() + min(.5, self.site.gripper.completion_timeout_s)
                previous_raw = None
                while True:
                    if monotonic() >= deadline:
                        raise MotionSafetyError('夹爪最后一个位置目标尚未确认停稳')
                    jaw = self._read_jaw()
                    stopped = self._jaw_stop_confirmed(jaw)
                    if stopped and jaw.opening_raw == previous_raw:
                        break
                    previous_raw = jaw.opening_raw if stopped else None
                    sleep(.02)
            except Exception as exc:
                errors.append(str(exc))
        if self._arm_sent:
            try:
                deadline = monotonic() + min(.5, self.site.motion.completion_timeout_s)
                while self.arm._trajectory() != 0:
                    if monotonic() >= deadline:
                        raise MotionSafetyError('控制器止停后仍有活动轨迹')
                    sleep(.02)
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise MotionSafetyError('止停未确认，请立即使用现场停止装置 · ' + ' · '.join(errors))


def _require_cycle_time(deadline):
    if monotonic() >= deadline:
        raise HardwareTimeout('PPO 周期超时，停止发送后续动作')
