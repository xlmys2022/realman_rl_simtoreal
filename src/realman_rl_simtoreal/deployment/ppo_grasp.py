"""RealMan 传统启动、PPO Reach 与 PPO Lift 的交接和有界执行。"""

from collections import deque
from dataclasses import asdict, dataclass, replace
from time import monotonic, sleep

import numpy as np

from ..hardware import HardwareTimeout
from ..hardware.realman import RealManGripper
from ..hardware.safety import MotionLimits, MotionSafetyError, MotionSpeedMonitor
from ..simulation.devices.mujoco_gripper import MAX_WIDTH, SIGNS, width_to_angle
from ..simulation.runtime.observation_presets import REALMAN_TRANSFER_MAX_OBJECT_RADIUS_M
from ..tasks.grasp.tabletop_policy_io import VisualPolicyProprioception
from .calibration import CalibrationError
from .ppo_preflight import (
    _require_policy_frames, assess_policy_target, assess_policy_waypoints, capture_policy_target,
    require_policy_camera,
)
from .ppo_startup import JAW_IDLE_MODES, START_GAP_TOLERANCE_M, empty_workcell


LIVE_CONTROL_PERIOD_MS = 100
LIVE_CYCLE_TOLERANCE_S = .020
COLLISION_STAGE_CHECK_PERIOD_S = .25
JAW_POSITION_TOLERANCE_M = .0005
JAW_POSITION_ACK_SETTLE_S = .25
GRIP_FORCE_RECOVERY_S = .60
PREGRASP_TOLERANCE_M = .001
TCP_SETTLED_M_S = .001
TCP_BOUNDARY_CLEARANCE_M = .00015
TCP_FLOOR_COMMAND_CLEARANCE_M = .00030
TCP_FLOOR_READBACK_TOLERANCE_M = .00010
TCP_MIN_TARGET_CHANGE_M = .00005
TCP_SETTLED_SEGMENT_ERROR_M = .00025


class _MissedFeedback(HardwareTimeout):
    """当前节拍已无有效配对样本，允许有限地补采。"""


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


@dataclass(frozen=True)
class PPOPlanarWorkspace:
    center_m: tuple[float, float]
    radius_m: float = REALMAN_TRANSFER_MAX_OBJECT_RADIUS_M

    def contains(self, point):
        return np.linalg.norm(np.asarray(point)[:2] - self.center_m) <= self.radius_m + 1e-9

    def bound_target(self, point):
        center = np.asarray(self.center_m)
        offset = point[:2] - center
        distance = np.linalg.norm(offset)
        radius = self.radius_m - TCP_BOUNDARY_CLEARANCE_M
        if distance <= radius:
            return point
        return np.r_[center + offset * (radius / distance), point[2]]

    def apply(self, site):
        center = np.asarray(self.center_m)
        motion = replace(site.motion, workspace_min_m=(*(center - self.radius_m), site.motion.workspace_min_m[2]),
                         workspace_max_m=(*(center + self.radius_m), site.motion.workspace_max_m[2]))
        return replace(site, motion=motion)


def _execute_reach(reach, transport, sample, *, log):
    target = transport.pregrasp_target
    if log is not None:
        log.stage('ppo_reach', target_tcp_base_m=target.tolist(), max_policy_steps=reach.max_steps)
    while True:
        error = float(np.linalg.norm(target - sample.tcp_base_m))
        in_position = error <= PREGRASP_TOLERANCE_M
        if in_position and transport.pregrasp_is_settled(sample):
            return dict(cycle=transport.cycle, target_tcp_base_m=target.tolist(),
                        measured_tcp_base_m=sample.tcp_base_m.tolist(), error_m=error,
                        gripper_width_m=sample.gripper_width_m)
        if transport.cycle >= reach.max_steps:
            raise HardwareTimeout(f'PPO Reach 未在时限内停稳到达预夹取位 · TCP 距目标 {error * 1000:.2f} mm')
        if in_position:
            action, candidate = np.zeros(3), sample.tcp_reference_base_m
        else:
            action, candidate = reach.request(sample, target)
        sample = transport.advance_policy_cycle(
            cycle=transport.cycle, scheduled_s=transport.scheduled_s, normalized_action=action,
            tcp_candidate_base_m=candidate, jaw_target_m=reach.config.initial_width)
        _guard_sample(sample, transport.site.motion, check_speed=False)


def execute_ppo_grasp(policy, transport, limits, confirm, *, reach=None, log=None):
    """执行人工批准的一次有界回合。

    transport 的 check_ready 返回已经核验的设备快照，preview_reach 检查动作目标。
    capture_confirmed_start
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
    period = policy.config.control_period if reach is None else policy.control_period_s
    details = dict(snapshot, checkpoint_sha256=policy.checkpoint_sha256,
                   control_period_s=period, max_policy_steps=policy.config.max_steps,
                   max_policy_duration_s=period * policy.config.max_steps,
                   workspace_min_m=list(limits.workspace_min_m), workspace_max_m=list(limits.workspace_max_m),
                   max_tcp_speed_m_s=limits.max_linear_speed_m_s)
    preview = None
    if reach is not None:
        preview = transport.preview_reach()
        reach.check_target(np.asarray(preview['pregrasp_tcp_base_m']))
        if log is not None:
            log.stage('awaiting_ppo_confirmation', **preview)
        details.update(reach_checkpoint_sha256=reach.checkpoint_sha256, max_reach_duration_s=period * reach.max_steps,
                       pregrasp_clearance_m=transport.site.geometry.pregrasp_clearance_m, **preview)
    if confirm('ppo_grasp', details) is not True:
        raise MotionSafetyError('PPO 抓取回合未获人工确认')
    attempted = False
    arrival = None
    try:
        if reach is None:
            frame, sample, rotation = transport.capture_confirmed_start(snapshot)
            _guard_sample(sample, limits)
            decision = policy.start(frame, sample, tcp_rotation_base=rotation)
        else:
            _, sample, _ = transport.capture_confirmed_start(snapshot, reach_preview=preview)
            _guard_sample(sample, limits, check_speed=False)
            attempted = True
            arrival = _execute_reach(reach, transport, sample, log=log)
            if log is not None:
                log.stage('pregrasp', **arrival)
            frame, sample, rotation = transport.capture_lift_start()
            _guard_sample(sample, limits, check_speed=False)
            if log is not None:
                log.stage('ppo_lift', start_tcp_base_m=sample.tcp_base_m.tolist())
            decision = policy.start(frame, sample, tcp_rotation_base=rotation,
                                    pregrasp_tcp_base_m=transport.pregrasp_target)
        while decision['status'] == 'policy_request':
            if reach is None:
                limits.require_segment(sample.tcp_reference_base_m, decision['sim_envelope_ik_candidate_base_m'])
            # 下发异常也可能已经运动。进入该调用前就记录需要止停。
            attempted = True
            sample = transport.advance_policy_cycle(
                cycle=decision['cycle'], scheduled_s=decision['scheduled_s'],
                normalized_action=decision['action'],
                tcp_candidate_base_m=decision['sim_envelope_ik_candidate_base_m'],
                jaw_target_m=decision['jaw_target_m'])
            _guard_sample(sample, limits, check_speed=reach is None)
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
    result = {**decision, 'motion_sent': attempted}
    if arrival is not None:
        result['ppo_reach_arrival'] = arrival
    return result


def _feedback_workspace_point(limits, point):
    """为下界检查吸收极小的实机回读偏差，原始回读仍用于速度、路径和策略。"""
    floor = limits.workspace_min_m[2]
    if floor - TCP_FLOOR_READBACK_TOLERANCE_M <= point[2] < floor:
        return np.r_[point[:2], floor]
    return point


def _guard_sample(sample, limits, *, check_speed=True):
    if not isinstance(sample, VisualPolicyProprioception):
        raise MotionSafetyError('PPO 执行需要实测本体状态')
    limits.require_in_workspace(_feedback_workspace_point(limits, sample.tcp_base_m), '实测 TCP')
    limits.require_in_workspace(sample.tcp_reference_base_m, '已接受 TCP 参考')
    if check_speed and np.linalg.norm(sample.tcp_velocity_base_m_s) > limits.max_linear_speed_m_s:
        raise MotionSafetyError('实测 TCP 线速度超出现场限值')


class RealManPPOTransport:
    """用同一 SDK 连接执行有界的直线目标和 EG2 位置指令。"""

    def __init__(self, policy, site, arm, camera, gaps, *, warm_up, workspace_regions=None,
                 planar_workspace=None, record=None):
        self.policy = policy
        self.site = site
        self.arm = arm
        self.camera = camera
        self.gaps = gaps
        self.warm_up = warm_up
        self._regions = workspace_regions or (site.motion,)
        self._planar_workspace = planar_workspace
        self.gripper = RealManGripper(arm, limits=site.gripper)
        self._scene = empty_workcell(policy.config)
        self._finger_qadr = [int(self._scene.model.joint(name).qposadr[0]) for name in SIGNS]
        self._finger_signs = np.array(list(SIGNS.values()))
        self._record = record
        self._period = policy.control_period_s
        self._cycle_timeout_ms = min(arm.timeout_ms, round(self._period * 1000))
        self._receive_timeout_ms = arm.timeout_ms
        self._read_to_resync = None
        self._pair_latency = deque(maxlen=12)
        self._joint_step = policy.config.joint_step
        self._speed = MotionSpeedMonitor(site.motion.max_linear_speed_m_s,
                                         np.rad2deg(self._joint_step / policy.config.control_period))
        self._tcp_step = min(site.motion.max_step_m, site.motion.max_linear_speed_m_s * self._period,
                             policy.config.tcp_request_speed_limit_m_s * policy.config.control_period)
        self._arm_sent = self._jaw_sent = self._stopped = False
        self._pending = None
        self._jaw_sent_at = None
        self._force_pick_at = None
        self._grip_verified = False
        self._grip_loss_at = None
        self._arm_command_latency_s = self._jaw_command_latency_s = 0.
        self._cycle = 0
        self.skipped_feedback_cycles = 0
        self.pregrasp_target = None
        self._reaching = False

    @property
    def cycle(self):
        return self._cycle

    @property
    def scheduled_s(self):
        return self._epoch_s + self._cycle * self._period

    @property
    def motion_sent(self):
        return self._arm_sent or self._jaw_sent

    def _emit(self, event, **values):
        if self._record is not None:
            self._record(event, **values)

    @staticmethod
    def _region_contains(region, point):
        point = np.asarray(point)
        return np.all(point >= region.workspace_min_m) and np.all(point <= region.workspace_max_m)

    def _require_site_point(self, point, label):
        xyz = self.site.motion.require_in_workspace(point, label)
        if not any(self._region_contains(region, xyz) for region in self._regions):
            raise MotionSafetyError(f'{label}超出现场批准的工作空间 · {xyz.tolist()}')
        if self._planar_workspace is not None and not self._planar_workspace.contains(xyz):
            raise MotionSafetyError(f'{label}超出 PPO XY 半径 · {xyz.tolist()}')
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

    def _set_timeout(self, timeout_ms):
        if self._receive_timeout_ms != timeout_ms:
            self.arm._set_receive_timeout(timeout_ms)
            self._receive_timeout_ms = timeout_ms

    def _read_feedback(self, name, read, timeout_ms):
        self._set_timeout(timeout_ms)
        try:
            return read()
        except HardwareTimeout as exc:
            self._read_to_resync = name, read
            raise _MissedFeedback(f'{name} 缺测（等待 {timeout_ms} ms） · {exc}') from exc

    def _recover_feedback(self):
        if self._read_to_resync is not None:
            name, read = self._read_to_resync
            # 下一条请求仍查询同一端点。丢弃可能晚到的首个回包，再取整组新反馈。
            self._read_feedback(name, read, self._cycle_timeout_ms)
            self._read_feedback(name, read, self._cycle_timeout_ms)
            self._read_to_resync = None
            self._emit('feedback_resynchronized', endpoint=name)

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
        speed = self.site.geometry.speed_pct
        grip = self.site.gripper
        commands = [dict(name='rm_movel', args=['policy_tcp_pose', speed, 0, 0, 0]),
                    dict(name='rm_set_gripper_position', args=['policy_opening_raw', False, 1]),
                    dict(name='rm_set_gripper_pick_on', args=[grip.close_speed_raw, grip.close_force_raw, False, 1])]
        return dict(controller=self.arm.identity, frames=frames, collision_stage=self._collision_stage,
                    observation_tcp_base_m=self.policy.start_tcp_base_m.tolist(),
                    measured_tcp_base_m=self._start.tcp.tolist(), max_tcp_step_m=self._tcp_step,
                    gripper=asdict(jaw), gripper_width_m=self._jaw_start_width_m,
                    gripper_calibration=str(self.gaps.path),
                    gripper_opening_uses_closing_curve=self.gaps.opening_uses_closing,
                    max_gripper_feedback_force_g=self.site.gripper.held_force_g[1],
                    arm_speed_pct=speed, sdk_commands=commands,
                    planar_workspace_base_m=(asdict(self._planar_workspace) if self._planar_workspace else None),
                    workspace_regions_m=[dict(min=list(region.workspace_min_m), max=list(region.workspace_max_m))
                                         for region in self._regions])

    def preview_reach(self):
        """在请求人工批准前，用观察位实测方块中心检查整条任务的目标。"""
        try:
            _, _, report = self._capture_start(self._start, use_frame=False, capture_stage='before_confirmation')
        finally:
            self._set_timeout(self.arm.timeout_ms)
        return dict(cube_center_base_m=report['final_cube_center_base_m'], **report['planned_targets'])

    def capture_confirmed_start(self, snapshot, *, reach_preview=None):
        _require_policy_frames(self.arm)
        live = self.arm._motion_snapshot()
        self.arm._require_same_start(self._start, live)
        if (live.collision_stage != snapshot['collision_stage']
                or self.arm.read_max_line_speed() != self._controller_speed
                or any(not np.array_equal(getattr(self._start, name), getattr(live, name))
                       for name in ('joint_low', 'joint_high'))):
            raise MotionSafetyError('人工确认期间控制器保护设置变化')
        self._require_initial_jaw_still(self._read_start_jaw(), '人工确认期间')
        sample, rotation, report = self._capture_start(live, use_frame=reach_preview is None,
                                                       capture_stage='after_confirmation')
        if reach_preview is not None:
            center = np.asarray(report['final_cube_center_base_m'])
            shift = np.linalg.norm(center - reach_preview['cube_center_base_m'])
            limit = self.site.geometry.max_target_shift_m
            if shift > limit:
                raise MotionSafetyError(f'确认期间方块中心偏移 {shift * 1000:.2f} mm（限值 {limit * 1000:g} mm），'
                                        '请重新预检并确认')
            self.pregrasp_target = np.asarray(reach_preview['pregrasp_tcp_base_m'])
            self._reaching = True
        return None, sample, rotation

    def pregrasp_is_settled(self, sample):
        self._require_initial_jaw_still(self._last_jaw, 'Reach 阶段')
        return (self._pending is None and self._last_trajectory == 0
                and np.linalg.norm(sample.tcp_velocity_base_m_s) <= TCP_SETTLED_M_S)

    def capture_lift_start(self):
        self._set_timeout(self.arm.timeout_ms)
        preview = self.arm._motion_snapshot()
        if (np.linalg.norm(preview.tcp - self.pregrasp_target) > PREGRASP_TOLERANCE_M
                or preview.collision_stage != self._collision_stage
                or self.arm.read_max_line_speed() != self._controller_speed
                or any(not np.array_equal(getattr(self._start, name), getattr(preview, name))
                       for name in ('joint_low', 'joint_high', 'controller_tool'))):
            raise MotionSafetyError('预夹取交接时机械臂未到位或控制器设置变化')
        self._require_initial_jaw_still(self._read_start_jaw(), '预夹取交接时')
        self.policy.reset()
        sample, rotation, report = self._capture_start(
            preview, pregrasp=self.pregrasp_target, capture_stage='lift_handoff')
        center = np.asarray(report['final_cube_center_base_m'])
        max_shift_m = self.site.geometry.max_target_shift_m
        shift = np.linalg.norm(center[:2] - self.pregrasp_target[:2])
        alignment = np.linalg.norm(center[:2] - sample.tcp_base_m[:2])
        self._emit('pregrasp_vision_check', target_shift_m=float(shift), alignment_m=float(alignment),
                   max_shift_m=max_shift_m)
        if max(shift, alignment) > max_shift_m:
            raise MotionSafetyError('预夹取位复拍的方块中心偏移或夹指对中误差超出现场限值')
        self.lift_cube_center = center
        self._reaching = False
        return None, sample, rotation

    def _capture_start(self, live, *, capture_stage, pregrasp=None, use_frame=True):
        policy, limits = self.policy, self.site.motion
        self._collision_checked_s = live.state.request_end_s
        estimate, tracker = capture_policy_target(policy.config, self.site, policy.calibration, self.arm, self.camera,
                                                  tracker=policy.interface.tracker)
        observation = estimate.last_observation
        if observation is None or observation.tracking is None or observation.yaw_rad is None:
            raise MotionSafetyError('最后一帧缺少有效的实时检测或方块方向')
        if use_frame:
            policy.prepare_start_frame(observation.sample.to_frame(observation.T_base_color), reuse_detection=True)
        self._jaw_raw = None
        self._jaw_reference = policy.config.initial_width
        self._jaw_command_direction = 'closing'
        self._tcp_reference = live.tcp.copy()
        self._last_arm = self._last_jaw = None
        for attempt in range(self.policy.max_skipped_cycles + 2):
            try:
                self._recover_feedback()
                sample, rotation = self._read_sample(ik_fraction=1.)
                break
            except _MissedFeedback as exc:
                self._emit('feedback_missed', cycle=0, error=str(exc))
                if attempt > self.policy.max_skipped_cycles:
                    raise HardwareTimeout(f'PPO 起始臂爪反馈连续缺测 · {exc}') from exc
        self._jaw_command_width_m = sample.gripper_width_m
        current = replace(live, state=self._last_arm, tcp=sample.tcp_base_m, rotation=rotation)
        self.arm._require_same_start(live, current)
        self._require_initial_jaw_still(self._last_jaw, '起始帧采集期间')
        tcp = self._last_arm.T_base_flange @ limits.T_flange_tcp
        report = assess_policy_target(policy, self.site, policy.calibration, tcp, estimate, tracker,
                                      pregrasp_tcp_base_m=pregrasp)
        if report['final_frame_accepted']:
            report['planned_targets'], workspace_rejections = assess_policy_waypoints(
                self.site, self._regions, report['final_cube_center_base_m'], lift_height_m=policy.config.lift_height)
            report['start_rejections'].extend(workspace_rejections)
        self._emit('vision_preflight', capture_stage=capture_stage, **report)
        if report['start_rejections']:
            center_mm = (np.asarray(report['final_cube_center_base_m']) * 1000).round(2).tolist()
            raise MotionSafetyError('PPO 起始帧未通过 · ' + ' · '.join(report['start_rejections'])
                                    + f' · Base 方块中心 {center_mm} mm')
        yaw = np.deg2rad(report['stationary_batch']['gripper_edge_error_deg_by_tcp_axis'][
            self.site.geometry.closing_axis_tcp])
        self._cube_span_m = policy.calibration.cube_edge_m * (np.cos(yaw) + np.sin(yaw))
        self._tcp_reference = sample.tcp_base_m.copy()
        sample = replace(sample, tcp_reference_base_m=self._tcp_reference)
        self._epoch_s, self._cycle = sample.timestamp_s, 0
        return sample, rotation, report

    def _jaw_position_complete(self, jaw, width):
        before = self._jaw_before_command
        moved = abs(jaw.opening_raw - before.opening_raw) >= 2
        if jaw.mode == 6:
            return self._jaw_command_direction == 'closing' and (moved or before.mode != 6)
        if jaw.mode not in JAW_IDLE_MODES or abs(width - self._jaw_command_width_m) > JAW_POSITION_TOLERANCE_M:
            return False
        if moved:
            return True
        # 位置回执成功后可能仍停在原始编码量附近。连续新回读在容差内时结束该小步。
        previous = self._last_jaw
        settled = (jaw.timestamp_s - self._jaw_sent_at >= JAW_POSITION_ACK_SETTLE_S
                   and previous is not None and self._jaw_sent_at < previous.timestamp_s < jaw.timestamp_s
                   and previous.mode == jaw.mode and abs(jaw.opening_raw - previous.opening_raw) <= 2)
        if settled:
            self._emit('jaw_position_settled_in_tolerance', raw=jaw.opening_raw,
                       requested_width_m=self._jaw_command_width_m, measured_width_m=width)
        return settled

    def _check_grip_feedback(self, jaw):
        if self._force_pick_at is not None:
            if self.gripper._has_grip(jaw):
                self._force_pick_at = None
                self._grip_verified = True
                self._emit('grip_verified', opening_raw=jaw.opening_raw, force_g=jaw.force_g)
                return True
            elif jaw.mode == 2 and jaw.opening_raw == self.site.gripper.empty_closed_feedback_raw:
                raise MotionSafetyError('力控闭合到达空爪停点，方块未夹住')
            elif jaw.timestamp_s - self._force_pick_at >= self.site.gripper.completion_timeout_s:
                raise HardwareTimeout('力控闭合未获得现场验收的夹距和力回读')
        if not self._grip_verified:
            return False
        if self.gripper._has_grip(jaw):
            if self._grip_loss_at is not None:
                self._emit('grip_force_recovered', recovery_s=jaw.timestamp_s - self._grip_loss_at,
                           opening_raw=jaw.opening_raw, force_g=jaw.force_g)
            self._grip_loss_at = None
            return True

        lo, hi = self.site.gripper.held_feedback_raw
        detail = f'模式 {jaw.mode}，开口 {jaw.opening_raw}，力 {jaw.force_g} g'
        if jaw.mode not in (4, 6) or not lo <= jaw.opening_raw <= hi:
            raise MotionSafetyError('抬升中失去有效夹持 · ' + detail)
        if self._grip_loss_at is None:
            self._grip_loss_at = jaw.timestamp_s
            self._emit('grip_force_recovery_wait', opening_raw=jaw.opening_raw, force_g=jaw.force_g)
        if jaw.timestamp_s - self._grip_loss_at >= GRIP_FORCE_RECOVERY_S:
            raise MotionSafetyError('持续力控夹持未恢复 · ' + detail)
        return False

    def _requires_force_pick(self, tcp, requested_width):
        if self._reaching or self.pregrasp_target is None or self._grip_verified:
            return False
        if self._force_pick_at is not None:
            return True
        geometry = self.site.geometry
        span = self._cube_span_m
        return (tcp[2] <= geometry.grasp_tcp_z_base_m + PREGRASP_TOLERANCE_M
                and np.linalg.norm(tcp[:2] - self.lift_cube_center[:2]) <= geometry.max_target_shift_m
                and span - .004 <= self._width_m <= span + .003 and requested_width <= span)

    def _read_sample(self, *, ik_fraction, release_s=None):
        timeout_ms = self._cycle_timeout_ms
        started = monotonic()
        state = self._read_feedback('机械臂状态', self.arm.read_state, timeout_ms)
        tcp, rotation = self.arm._check_motion_state(state, self._start.joint_low, self._start.joint_high,
                                                    self._start.controller_tool, check_workspace=False)
        checked = _feedback_workspace_point(self.site.motion, tcp)
        self._require_site_point(checked, '实测 TCP')
        if checked is not tcp:
            self._emit('tcp_floor_readback_tolerance', tcp_base_m=tcp.tolist())
        if not np.allclose(rotation, self._start.rotation, atol=.005, rtol=0):
            raise MotionSafetyError('PPO 执行中检测到腕姿变化')
        if self._reaching and tcp[2] < self.pregrasp_target[2] - PREGRASP_TOLERANCE_M:
            raise MotionSafetyError('Reach 实测 TCP 低于预夹取交接高度')
        self._speed.observe(state, tcp)
        tcp_velocity = np.zeros(3)
        if self._last_arm is not None:
            dt_arm = state.timestamp_s - self._last_arm.timestamp_s
            last_tcp = self._last_arm.T_base_flange @ self.site.motion.T_flange_tcp
            tcp_velocity = (tcp - last_tcp[:3, 3]) / dt_arm
        jaw_started = monotonic()
        if jaw_started >= state.request_start_s + self._period:
            raise _MissedFeedback('机械臂读回已用完整控制周期')
        jaw = self._read_feedback('夹爪状态', self._read_jaw, timeout_ms)
        received = monotonic()
        grip_contact = self._check_grip_feedback(jaw)
        direction = {4: 'closing', 5: 'opening', 6: 'closing'}.get(jaw.mode, self._jaw_command_direction)
        width = self.gaps.gap_from_feedback(jaw.opening_raw, direction)
        if width > MAX_WIDTH:
            raise MotionSafetyError('实测夹距超出策略装配覆盖范围')
        if self._jaw_sent_at is not None:
            if self._jaw_position_complete(jaw, width):
                self._jaw_sent_at = None
            elif jaw.timestamp_s - self._jaw_sent_at >= self.site.gripper.completion_timeout_s:
                raise HardwareTimeout('夹爪位置指令未确认到位或力控停止')
        elif self._force_pick_at is None and jaw.mode in (4, 5):
            raise MotionSafetyError('检测到 PPO 会话以外的夹爪运动')
        if self._reaching:
            self._require_initial_jaw_still(jaw, 'Reach 阶段')
        width_velocity = 0.
        if self._last_jaw is not None:
            dt_jaw = jaw.timestamp_s - self._last_jaw.timestamp_s
            if dt_jaw <= 0:
                raise HardwareTimeout('夹爪回读时间倒序')
            last_width = self.gaps.gap_from_feedback(self._last_jaw.opening_raw, direction)
            width_velocity = (width - last_width) / dt_jaw
        pair_span = received - state.request_start_s
        skew = jaw.timestamp_s - state.timestamp_s
        if skew < 0:
            raise HardwareTimeout('臂爪回读时间倒序')
        if pair_span > self._period or skew > self._period / 2:
            raise _MissedFeedback(f'臂爪配对用时 {pair_span * 1000:.1f} ms，'
                                  f'时间中点差 {skew * 1000:.1f} ms')
        trajectory = self._read_feedback('控制器轨迹', self.arm._trajectory, timeout_ms)
        self._check_pending_arm(tcp, trajectory)
        self._check_collision_stage()
        ready_s = monotonic()
        if release_s is not None and ready_s < release_s:
            sleep(release_s - ready_s)
        stamp = monotonic()
        if release_s is not None and stamp - release_s > self.policy.cycle_tolerance_s:
            raise _MissedFeedback(f'PPO 本体样本晚到 {(stamp - release_s) * 1000:.1f} ms')
        if stamp - state.request_start_s > self._period:
            raise _MissedFeedback(f'PPO 本体样本发布时年龄 {(stamp - state.request_start_s) * 1000:.1f} ms')
        self._pair_latency.append(ready_s - started)
        self._last_arm_latency_s = state.request_end_s - state.request_start_s
        self._jaw_read_latency_s = received - jaw_started
        self._last_arm, self._last_jaw = state, jaw
        self._last_trajectory = trajectory
        self._width_m = width
        self._emit('feedback', release_s=release_s, sample_timestamp_s=stamp,
                   pair_latency_s=pair_span, arm_latency_s=self._last_arm_latency_s,
                   jaw_latency_s=self._jaw_read_latency_s, midpoint_skew_s=skew,
                   tcp_base_m=tcp.tolist(), tcp_velocity_base_m_s=tcp_velocity.tolist(),
                   tcp_reference_base_m=self._tcp_reference.tolist(), joint_deg=state.joint_deg.tolist(),
                   gripper_width_m=width, jaw_reference_m=self._jaw_reference, jaw_mode=jaw.mode,
                   gripper_width_velocity_m_s=width_velocity, jaw_force_g=jaw.force_g,
                   jaw_opening_raw=jaw.opening_raw, grip_contact=grip_contact,
                   ik_fraction=ik_fraction, trajectory=trajectory)
        return VisualPolicyProprioception(stamp, tcp, tcp_velocity, width, width_velocity,
                                          self._jaw_reference, self._tcp_reference, ik_fraction,
                                          grip_contact=grip_contact), rotation

    def _check_collision_stage(self):
        if monotonic() - self._collision_checked_s < COLLISION_STAGE_CHECK_PERIOD_S:
            return
        if self._read_feedback('碰撞保护等级', self.arm.read_collision_stage,
                               self._cycle_timeout_ms) != self._collision_stage:
            raise MotionSafetyError('PPO 碰撞保护等级变化')
        self._collision_checked_s = monotonic()

    def _check_pending_arm(self, actual, trajectory):
        if trajectory not in (0, 2) or (self._pending is None and trajectory):
            raise MotionSafetyError('出现 PPO 会话以外的控制器轨迹')
        if self._pending is None:
            return
        start, target, _, began = self._pending
        delta = target - start
        closest = start + delta * np.clip((actual - start) @ delta / (delta @ delta), 0., 1.)
        if np.linalg.norm(actual - closest) > self.site.motion.max_path_error_m:
            raise MotionSafetyError('实测 TCP 偏离 PPO 直线段')
        error = np.linalg.norm(actual - target)
        age = monotonic() - began
        settled = False
        if trajectory == 0 and self._last_trajectory == 0 and self._last_arm is not None and age >= .30:
            previous = (self._last_arm.T_base_flange @ self.site.motion.T_flange_tcp)[:3, 3]
            settled = np.linalg.norm(actual - previous) <= TCP_MIN_TARGET_CHANGE_M
        if trajectory == 0 and (error <= .0001 or (settled and error <= TCP_SETTLED_SEGMENT_ERROR_M)):
            self._pending = None
            if error > .0001:
                self._emit('arm_segment_settled', tracking_error_m=float(error), tcp_base_m=actual.tolist())
        elif age >= self.site.motion.completion_timeout_s:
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

    def _geometry_rejection(self, start, target, jaw_width_m):
        widths = (self._width_m,) if jaw_width_m == self._width_m else (
            self._width_m, (self._width_m + jaw_width_m) / 2, jaw_width_m)
        joints = (start,) if np.array_equal(start, target) else (start, (start + target) / 2, target)
        for gap in widths:
            self._scene.data.qpos[self._finger_qadr] = self._finger_signs * width_to_angle(gap)
            for joint in joints:
                safe, reason = self._scene.reference_is_safe(joint, held=False)
                if not safe:
                    return reason
        return None

    def _linear_target(self, actual, candidate, joints, jaw_width):
        if self._pending is not None:
            return None, None, 0., 'arm_in_flight'
        if np.linalg.norm(candidate - self._tcp_reference) < 1e-6:
            return None, None, 1., None
        kin, base = self._scene.kinematics, self._scene.base_position
        lower, upper = np.deg2rad((self._start.joint_low, self._start.joint_high))
        motion = self.site.motion
        checked_actual = _feedback_workspace_point(motion, actual)
        origin = actual if checked_actual is not actual else self._tcp_reference
        region_targets = []
        for region in self._regions:
            if not self._region_contains(region, checked_actual):
                continue
            low = np.asarray(region.workspace_min_m) + TCP_BOUNDARY_CLEARANCE_M
            high = np.asarray(region.workspace_max_m) - TCP_BOUNDARY_CLEARANCE_M
            low[2] = max(low[2], motion.workspace_min_m[2] + TCP_FLOOR_COMMAND_CLEARANCE_M)
            if self._reaching:
                low[2] = max(low[2], self.pregrasp_target[2])
            if np.any(low >= high):
                continue
            bounded = np.clip(candidate, low, high)
            if self._planar_workspace is not None:
                bounded = self._planar_workspace.bound_target(bounded)
            region_targets.append((float(np.linalg.norm(candidate - bounded)), region, bounded))
        reason = 'workspace_limit'
        for _, region, bounded in sorted(region_targets, key=lambda item: item[0]):
            delta = bounded - origin
            if np.linalg.norm(delta) < TCP_MIN_TARGET_CHANGE_M:
                reason = 'below_move_resolution'
                continue
            for index in range(8):
                fraction = .5 ** index
                target = origin + fraction * delta
                distance = np.linalg.norm(target - actual)
                if distance > self._tcp_step or not self._region_contains(region, target):
                    continue
                if self._reaching and target[2] < self.pregrasp_target[2] - 1e-9:
                    continue
                if distance < 1e-6 or np.linalg.norm(target - origin) < TCP_MIN_TARGET_CHANGE_M:
                    break
                motion.require_segment(checked_actual, target)
                solved = kin.solve_ik(target + base, joints, self._start.rotation,
                                      max_iterations=20, max_step=.02, position_tolerance=2e-6)
                reason = 'joint_limit_or_ik'
                if (not solved.success or np.max(abs(solved.q - joints)) > self._joint_step
                        or not np.all((lower <= solved.q) & (solved.q <= upper))):
                    continue
                collision = self._geometry_rejection(joints, solved.q, jaw_width)
                if collision is not None:
                    reason = collision
                    continue
                applied = np.linalg.norm(target - self._tcp_reference)
                requested = np.linalg.norm(candidate - self._tcp_reference)
                fraction = min(1., float(applied / requested))
                return target, solved.q, fraction, 'workspace_limited' if not np.array_equal(candidate, bounded) else None
        return None, None, 0., reason

    def _read_next_feedback(self, read_lead_s, fraction):
        last_slot = self._cycle + 1 + self.policy.max_skipped_cycles
        tolerance = self.policy.cycle_tolerance_s
        for slot in range(self._cycle + 1, last_slot + 1):
            skipped = slot - self._cycle - 1
            release = self._epoch_s + slot * self._period
            try:
                self._recover_feedback()
                now = monotonic()
                if now >= release + tolerance:
                    raise _MissedFeedback('回读开始前已错过发布窗口')
                if now < release - read_lead_s:
                    sleep(release - read_lead_s - now)
                sample, _ = self._read_sample(ik_fraction=0. if skipped else fraction, release_s=release)
            except _MissedFeedback as exc:
                self._emit('feedback_missed', cycle=slot, error=str(exc))
                if slot == last_slot:
                    raise HardwareTimeout(f'PPO 第 {slot} 周期反馈连续缺测 · {exc}') from exc
                continue
            self._cycle = slot
            self.skipped_feedback_cycles += skipped
            return sample
        raise HardwareTimeout('PPO 未收到可用的本体反馈')

    def advance_policy_cycle(self, *, cycle, scheduled_s, normalized_action, tcp_candidate_base_m, jaw_target_m):
        self.arm._require_motion_enabled()
        if (self._stopped or self._read_to_resync is not None or cycle != self._cycle
                or abs(scheduled_s - self.scheduled_s) > 1e-8):
            raise MotionSafetyError('PPO 周期或通信状态不连续')
        candidate = np.asarray(tcp_candidate_base_m, dtype=float)
        if candidate.shape != (3,) or not np.isfinite(candidate).all():
            raise MotionSafetyError('策略 TCP 请求须为有限的 Base 三轴坐标')
        self._emit('policy_request', cycle=cycle, action=np.asarray(normalized_action).tolist(),
                   tcp_candidate_base_m=candidate.tolist(), jaw_target_m=jaw_target_m)

        # 使用最近成功的整组查询耗时，给下轮反馈留出窗口。
        read_lead_s = min(self._period * .75, max(self._pair_latency) + .005)
        send_until = min(self.scheduled_s + self._period - read_lead_s,
                         self._last_arm.request_start_s + self._period)
        if monotonic() >= send_until:
            self._emit('command_deferred', cycle=cycle, reason='feedback_budget')
            return self._read_next_feedback(read_lead_s, 0.)

        actual = (self._last_arm.T_base_flange @ self.site.motion.T_flange_tcp)[:3, 3]
        joints = np.deg2rad(self._last_arm.joint_deg)
        base = self._scene.base_position
        position, rotation = self._scene.kinematics.fk(joints)
        if (np.linalg.norm(position - base - actual) > .001
                or not np.allclose(rotation, self._start.rotation, atol=.005, rtol=0)):
            raise MotionSafetyError('实机关节与碰撞模型的 FK 不一致')
        unsafe = self._geometry_rejection(joints, joints, self._width_m)
        if unsafe is not None:
            raise MotionSafetyError(f'实测臂爪位置触发工位几何保护 · {unsafe}')

        margin = self.policy.config.jaw_margin
        if not np.isfinite(jaw_target_m) or not margin <= jaw_target_m <= MAX_WIDTH - margin:
            raise MotionSafetyError('策略夹距超出检查点的米制开口范围')
        jaw_latency_s = max(.008, self._jaw_command_latency_s, self._jaw_read_latency_s)
        if self._requires_force_pick(actual, jaw_target_m):
            if (self._force_pick_at is None and self._pending is None and self._jaw_sent_at is None
                    and monotonic() + jaw_latency_s < send_until):
                collision = self._geometry_rejection(joints, joints, 0.)
                if collision is not None:
                    raise MotionSafetyError(f'夹指闭合范围触发工位保护 · {collision}')
                self._jaw_sent = True
                self._force_pick_at = monotonic()
                self._emit('force_pick', cycle=cycle, continuous=True, speed_raw=self.site.gripper.close_speed_raw,
                           force_raw=self.site.gripper.close_force_raw)
                self.gripper._send_force_pick(continuous=True)
                self._emit('jaw_ack', cycle=cycle, latency_s=monotonic() - self._force_pick_at)
            self._jaw_reference = jaw_target_m
            return self._read_next_feedback(read_lead_s, 0.)
        if self._grip_loss_at is not None:
            self._emit('command_deferred', cycle=cycle, reason='awaiting_grip_confirmation')
            return self._read_next_feedback(read_lead_s, 0.)
        raw, applied_width, direction = (None, self._width_m, 'closing') if (
            self._reaching or self._grip_verified) else self._jaw_command(jaw_target_m)
        arm_end = joints if self._pending is None else self._pending[2]
        jaw_collision = self._geometry_rejection(joints, arm_end, applied_width)
        if jaw_collision is not None:
            if self._jaw_sent_at is not None or raw is None:
                raise MotionSafetyError(f'已下发的臂爪轨迹触发工位几何保护 · {jaw_collision}')
            self._emit('command_deferred', cycle=cycle, device='gripper', reason=jaw_collision)
            raw, applied_width = None, self._width_m
        target, target_joints, fraction, reason = self._linear_target(actual, candidate, joints, applied_width)
        if reason is not None:
            self._emit('arm_request_limited', cycle=cycle, reason=reason, ik_fraction=fraction)

        arm_latency_s = max(.008, self._arm_command_latency_s, self._last_arm_latency_s)
        if target is not None:
            if monotonic() + arm_latency_s < send_until:
                pose = self._start.state.controller_pose_m_rad.copy()
                pose[:3] = target  # 已复核 Base / Grip_plus。
                sent_at = monotonic()
                self._pending = actual, target, target_joints, sent_at
                self._arm_sent = True
                self._emit('arm_command', cycle=cycle, target_tcp_base_m=target.tolist())
                self.arm._send_linear_pose(pose, self.site.geometry.speed_pct)
                self._arm_command_latency_s = monotonic() - sent_at
                self._tcp_reference = target
                self._emit('arm_ack', cycle=cycle, latency_s=self._arm_command_latency_s)
            else:
                fraction = 0.
                self._emit('command_deferred', cycle=cycle, device='arm', reason='feedback_budget')

        if jaw_collision is None and (raw is None or monotonic() + jaw_latency_s < send_until):
            if raw is not None:
                self._jaw_sent = True
                self._jaw_before_command = self._last_jaw
                self._jaw_sent_at = monotonic()
                self._jaw_raw = raw
                self._jaw_command_width_m = applied_width
                self._jaw_command_direction = direction
                self._emit('jaw_command', cycle=cycle, target_raw=raw, applied_width_m=applied_width)
                self.gripper._send_position(raw)
                self._jaw_command_latency_s = monotonic() - self._jaw_sent_at
                self._emit('jaw_ack', cycle=cycle, latency_s=self._jaw_command_latency_s)
            self._jaw_reference = jaw_target_m
        elif raw is not None:
            self._emit('command_deferred', cycle=cycle, device='gripper', reason='feedback_budget')
        return self._read_next_feedback(read_lead_s, fraction)

    def stop_and_hold(self, reason):
        self._stopped = True
        self._emit('stop_requested', reason=reason, arm_motion_requested=self._arm_sent,
                   jaw_motion_requested=self._jaw_sent)
        errors = []
        try:
            self._set_timeout(min(self.arm.timeout_ms, 500))
        except Exception as exc:
            errors.append(str(exc))
        if self._arm_sent and (self._pending is not None or reason == 'ppo_fault'):
            try:
                self.arm.stop_motion()
            except Exception as exc:
                errors.append(str(exc))
        if self._jaw_sent:
            try:
                # 停止下发后独立核对夹爪是否停稳。
                deadline = monotonic() + min(.5, self.site.gripper.completion_timeout_s)
                last_sent = max(self._jaw_sent_at or 0., self._force_pick_at or 0.)
                stable = None
                while True:
                    if monotonic() >= deadline:
                        raise MotionSafetyError('夹爪尚未确认停稳')
                    jaw = self._read_jaw()
                    if jaw.mode in (4, 5) or jaw.timestamp_s - last_sent < JAW_POSITION_ACK_SETTLE_S:
                        stable = None
                    elif stable is None or jaw.mode != stable.mode or abs(jaw.opening_raw - stable.opening_raw) > 2:
                        stable = jaw
                    elif jaw.timestamp_s - stable.timestamp_s >= .10:
                        self._emit('jaw_stop_confirmed', opening_raw=jaw.opening_raw, mode=jaw.mode)
                        break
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
            self._emit('stop_unconfirmed', errors=errors)
            raise MotionSafetyError('止停未确认，请立即使用现场停止装置 · ' + ' · '.join(errors))
        self._emit('stop_confirmed')
