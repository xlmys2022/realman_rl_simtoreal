"""臂爪同步反馈、笛卡尔伺服、回执核验和故障止停。"""

from collections import deque
from dataclasses import asdict, dataclass, replace
from time import monotonic, sleep

import numpy as np

from . import HardwareTimeout
from ..control import CartesianFeedback, MAX_WIDTH
from .gripper import JAW_IDLE_MODES, RealManGripper
from .safety import MotionSafetyError, MotionSpeedMonitor


class MissedFeedback(HardwareTimeout):
    """此控制槽没有可发布的反馈，可按配置有限补采。"""


class FeedbackCycle:
    """按同步调用调度臂爪回读。超时后只重读失败端点，运动指令由调用方止停。"""

    def __init__(self, set_receive_timeout, timeout_ms, *, period_s, tolerance_s, max_skipped_cycles, record):
        self.period_s = period_s
        self.tolerance_s = tolerance_s
        self.max_skipped_cycles = max_skipped_cycles
        self.default_timeout_ms = timeout_ms
        self.timeout_ms = min(timeout_ms, round(period_s * 1000))
        self._set_receive_timeout = set_receive_timeout
        self._receive_timeout_ms = timeout_ms
        self._pending_read = None
        self._latencies = deque(maxlen=12)
        self._record = record
        self.cycle = 0
        self.skipped_cycles = 0

    @property
    def scheduled_s(self):
        return self._epoch_s + self.cycle * self.period_s

    @property
    def needs_resync(self):
        return self._pending_read is not None

    def set_timeout(self, timeout_ms):
        if self._receive_timeout_ms != timeout_ms:
            self._set_receive_timeout(timeout_ms)
            self._receive_timeout_ms = timeout_ms

    def read(self, endpoint, query):
        self.set_timeout(self.timeout_ms)
        try:
            return query()
        except HardwareTimeout as exc:
            self._pending_read = endpoint, query
            raise MissedFeedback(f'{endpoint} 缺测（等待 {self.timeout_ms} ms） · {exc}') from exc

    def _recover(self):
        if self._pending_read is not None:
            endpoint, query = self._pending_read
            # 丢弃可能迟到的同端点首包，确认下一包后再采整组状态。
            self.read(endpoint, query)
            self.read(endpoint, query)
            self._pending_read = None
            self._record('feedback_resynchronized', endpoint=endpoint)

    def read_initial(self, read_sample):
        for attempt in range(self.max_skipped_cycles + 2):
            try:
                self._recover()
                return read_sample(ik_fraction=1.0, cycle=0)
            except MissedFeedback as exc:
                self._record('feedback_missed', cycle=0, error=str(exc))
                if attempt > self.max_skipped_cycles:
                    raise HardwareTimeout(f'起始臂爪反馈连续缺测 · {exc}') from exc

    def start(self, stamp):
        self._epoch_s, self.cycle = stamp, 0

    def send_window(self, arm_request_start_s):
        # 保留最近一次最慢的整组查询时间及 5 ms 余量，先保证有新反馈。
        read_lead_s = min(self.period_s * 0.75, max(self._latencies) + 0.005)
        send_until = min(self.scheduled_s + self.period_s - read_lead_s, arm_request_start_s + self.period_s)
        return read_lead_s, send_until

    def publish(self, *, started_s, ready_s, release_s, request_start_s):
        if release_s is not None and ready_s < release_s:
            sleep(release_s - ready_s)
        stamp = monotonic()
        if release_s is not None and stamp - release_s > self.tolerance_s:
            raise MissedFeedback(f'本体样本晚到 {(stamp - release_s) * 1000:.1f} ms')
        if stamp - request_start_s > self.period_s:
            raise MissedFeedback(f'本体样本发布时年龄 {(stamp - request_start_s) * 1000:.1f} ms')
        self._latencies.append(ready_s - started_s)
        return stamp

    def read_next(self, read_sample, read_lead_s, fraction):
        last_slot = self.cycle + 1 + self.max_skipped_cycles
        for slot in range(self.cycle + 1, last_slot + 1):
            skipped = slot - self.cycle - 1
            release = self._epoch_s + slot * self.period_s
            try:
                self._recover()
                now = monotonic()
                if now >= release + self.tolerance_s:
                    raise MissedFeedback('回读开始前已错过发布窗口')
                if now < release - read_lead_s:
                    sleep(release - read_lead_s - now)
                sample, _ = read_sample(ik_fraction=0.0 if skipped else fraction, release_s=release, cycle=slot)
            except MissedFeedback as exc:
                self._record('feedback_missed', cycle=slot, scheduled_s=release, error=str(exc))
                if slot == last_slot:
                    raise HardwareTimeout(f'第 {slot} 周期反馈连续缺测 · {exc}') from exc
                continue
            self.cycle = slot
            self.skipped_cycles += skipped
            return sample
        raise HardwareTimeout('未收到可用的本体反馈')


COLLISION_STAGE_CHECK_PERIOD_S = 0.25
JAW_POSITION_TOLERANCE_M = 0.0005
JAW_POSITION_ACK_SETTLE_S = 0.25
GRIP_FORCE_RECOVERY_S = 0.60
HANDOFF_TOLERANCE_M = 0.001
TCP_SETTLED_M_S = 0.001
TCP_BOUNDARY_CLEARANCE_M = 0.00015
TCP_FLOOR_COMMAND_CLEARANCE_M = 0.00030
TCP_FLOOR_READBACK_TOLERANCE_M = 0.00010
TCP_MIN_TARGET_CHANGE_M = 0.00005
TCP_SETTLED_SEGMENT_ERROR_M = 0.00025


@dataclass(frozen=True)
class PlanarWorkspace:
    center_m: tuple[float, float]
    radius_m: float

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

    def enclose(self, motion):
        center = np.asarray(self.center_m)
        return replace(
            motion,
            workspace_min_m=(*(center - self.radius_m), motion.workspace_min_m[2]),
            workspace_max_m=(*(center + self.radius_m), motion.workspace_max_m[2]),
        )


def _feedback_workspace_point(limits, point):
    """为下界检查吸收极小的实机回读偏差，原始回读仍用于速度、路径和策略。"""
    floor = limits.workspace_min_m[2]
    if floor - TCP_FLOOR_READBACK_TOLERANCE_M <= point[2] < floor:
        return np.r_[point[:2], floor]
    return point


def guard_cartesian_feedback(sample, limits, *, check_speed=True):
    if not isinstance(sample, CartesianFeedback):
        raise MotionSafetyError('PPO 执行需要实测本体状态')
    limits.require_in_workspace(_feedback_workspace_point(limits, sample.tcp_base_m), '实测 TCP')
    limits.require_in_workspace(sample.tcp_reference_base_m, '已接受 TCP 参考')
    if check_speed and np.linalg.norm(sample.tcp_velocity_base_m_s) > limits.max_linear_speed_m_s:
        raise MotionSafetyError('实测 TCP 线速度超出现场限值')


class RealManCartesianServo:
    """在同一会话内串行执行有界 MoveL 及夹爪命令，每个设备仅保留一个在途目标。"""

    def __init__(
        self,
        arm,
        limits,
        gripper_limits,
        speed_pct,
        gaps,
        collision_model,
        *,
        table_z_m,
        period_s,
        tolerance_s,
        max_skipped_cycles,
        reference_period_s,
        request_speed_m_s,
        joint_step_rad,
        initial_width_m,
        initial_gap_tolerance_m,
        jaw_margin_m,
        jaw_step_m,
        workspace_regions=None,
        planar_workspace=None,
        record=None,
    ):
        self.arm = arm
        self.limits = limits
        self.gripper_limits = gripper_limits
        self.speed_pct = speed_pct
        self._table_z_m = table_z_m
        self.gaps = gaps
        self.gripper = RealManGripper(arm, limits=gripper_limits)
        self._scene = collision_model
        self._regions = workspace_regions or (limits,)
        self._planar_workspace = planar_workspace
        self._record = record
        self._period = period_s
        self.feedback = FeedbackCycle(
            arm._connection.set_receive_timeout,
            arm.timeout_ms,
            period_s=period_s,
            tolerance_s=tolerance_s,
            max_skipped_cycles=max_skipped_cycles,
            record=self._emit,
        )
        self._joint_step = joint_step_rad
        self._speed = MotionSpeedMonitor(limits.max_linear_speed_m_s, np.rad2deg(joint_step_rad / reference_period_s))
        self._tcp_step = min(
            limits.max_step_m, limits.max_linear_speed_m_s * period_s, request_speed_m_s * reference_period_s
        )
        self._initial_width = initial_width_m
        self._initial_gap_tolerance = initial_gap_tolerance_m
        self._jaw_margin = jaw_margin_m
        self._jaw_step = jaw_step_m
        self._arm_sent = self._jaw_sent = self._stopped = False
        self._pending = None
        self._jaw_sent_at = None
        self._force_pick_at = None
        self._grip_verified = False
        self._grip_loss_at = None
        self._arm_command_latency_s = self._jaw_command_latency_s = 0.0
        self._reach_floor_m = None
        self._force_grip_gate = None

    @property
    def motion_sent(self):
        return self._arm_sent or self._jaw_sent

    def restore_receive_timeout(self):
        self.feedback.set_timeout(self.feedback.default_timeout_ms)

    def _emit(self, event, **values):
        if self._record is not None:
            self._record(event, **values)

    @staticmethod
    def _region_contains(region, point):
        point = np.asarray(point)
        return np.all(point >= region.workspace_min_m) and np.all(point <= region.workspace_max_m)

    def _require_site_point(self, point, label):
        xyz = self.limits.require_in_workspace(point, label)
        if not any(self._region_contains(region, xyz) for region in self._regions):
            raise MotionSafetyError(f'{label}超出现场批准的工作空间 · {xyz.tolist()}')
        if self._planar_workspace is not None and not self._planar_workspace.contains(xyz):
            raise MotionSafetyError(f'{label}超出 PPO XY 半径 · {xyz.tolist()}')
        return xyz

    def _read_jaw(self):
        jaw = self.gripper.verify_ready(self.gripper.read_state())
        if abs(jaw.force_g) > self.gripper_limits.held_force_g[1]:
            raise MotionSafetyError(f'夹爪力读回超出现场范围 · {jaw.force_g} g')
        return jaw

    def _read_start_jaw(self):
        try:
            return self._read_jaw()
        except HardwareTimeout:
            # 此处尚未下发动作。丢弃超时后的第一个成功回包，再核对状态。
            self._read_jaw()
            return self._read_jaw()

    def _initial_jaw_width(self, jaw):
        width = self.gaps.gap_from_feedback(jaw.opening_raw, 'closing')
        initial = self._initial_width
        if jaw.mode not in JAW_IDLE_MODES or abs(width - initial) > self._initial_gap_tolerance:
            raise MotionSafetyError(f'在观察位须以位置模式停稳于 {initial * 1000:g} mm 开口')
        return width

    def _require_initial_jaw_still(self, jaw, stage):
        width = self._initial_jaw_width(jaw)
        if abs(width - self._jaw_start_width_m) > JAW_POSITION_TOLERANCE_M:
            raise MotionSafetyError(
                f'{stage}夹距变化超过 0.5 mm · 确认前 {self._jaw_start_width_m * 1000:.3f} mm，'
                f'当前 {width * 1000:.3f} mm'
            )

    def preflight(self, start):
        """锁存用于现场保护的快照和夹距，返回操作员确认需要的执行限值。"""
        self._start = start
        self._require_site_point(start.tcp, '实测观察位')
        self._collision_stage = start.collision_stage
        self._controller_speed = self.arm.read_max_line_speed()
        self.limits.require_speed(self.speed_pct, self._controller_speed)
        table_z = self._scene.table_height - self._scene.base_position[2]
        if not np.isclose(table_z, self._table_z_m, atol=0.001, rtol=0):
            raise MotionSafetyError('现场台面高度与用于碰撞预检的实测装配不符')
        jaw = self._read_start_jaw()
        self._jaw_start_width_m = self._initial_jaw_width(jaw)
        speed = self.speed_pct
        grip = self.gripper_limits
        commands = [
            dict(name='rm_movel', args=['policy_tcp_pose', speed, 0, 0, 0]),
            dict(name='rm_set_gripper_position', args=['policy_opening_raw', False, 1]),
            dict(name='rm_set_gripper_pick_on', args=[grip.close_speed_raw, grip.close_force_raw, False, 1]),
        ]
        return dict(
            collision_stage=self._collision_stage,
            measured_tcp_base_m=start.tcp.tolist(),
            max_tcp_step_m=self._tcp_step,
            gripper=asdict(jaw),
            gripper_width_m=self._jaw_start_width_m,
            gripper_calibration=str(self.gaps.path),
            gripper_opening_uses_closing_curve=self.gaps.opening_uses_closing,
            max_gripper_feedback_force_g=grip.held_force_g[1],
            arm_speed_pct=speed,
            sdk_commands=commands,
            planar_workspace_base_m=(asdict(self._planar_workspace) if self._planar_workspace else None),
            workspace_regions_m=[
                dict(min=list(region.workspace_min_m), max=list(region.workspace_max_m)) for region in self._regions
            ],
        )

    def verify_confirmed_start(self, collision_stage):
        live = self.arm.motion_snapshot()
        self.arm.require_same_start(self._start, live)
        if (
            live.collision_stage != collision_stage
            or self.arm.read_max_line_speed() != self._controller_speed
            or any(
                not np.array_equal(getattr(self._start, name), getattr(live, name))
                for name in ('joint_low', 'joint_high')
            )
        ):
            raise MotionSafetyError('人工确认期间控制器保护设置变化')
        self._require_initial_jaw_still(self._read_start_jaw(), '人工确认期间')
        return live

    def hold_jaw_above(self, floor_m):
        """预夹取交接前冻结夹距，并限制控制 TCP 的 Base Z 下界（m）。"""
        self._reach_floor_m = floor_m

    def is_settled(self, sample):
        self._require_initial_jaw_still(self._last_jaw, 'Reach 阶段')
        return (
            self._pending is None
            and self._last_trajectory == 0
            and np.linalg.norm(sample.tcp_velocity_base_m_s) <= TCP_SETTLED_M_S
        )

    def verify_handoff(self, target):
        self.restore_receive_timeout()
        preview = self.arm.motion_snapshot()
        if (
            np.linalg.norm(preview.tcp - target) > HANDOFF_TOLERANCE_M
            or preview.collision_stage != self._collision_stage
            or self.arm.read_max_line_speed() != self._controller_speed
            or any(
                not np.array_equal(getattr(self._start, name), getattr(preview, name))
                for name in ('joint_low', 'joint_high', 'controller_tool')
            )
        ):
            raise MotionSafetyError('预夹取交接时机械臂未到位或控制器设置变化')
        self._require_initial_jaw_still(self._read_start_jaw(), '预夹取交接时')
        return preview

    def enable_grasp(self, force_grip_gate):
        self._reach_floor_m = None
        self._force_grip_gate = force_grip_gate

    def read_initial(self, live):
        """取得静止起点的新反馈，核对拍摄期的关节、TCP 与开口。"""
        self._collision_checked_s = live.state.request_end_s
        self._jaw_raw = None
        self._jaw_reference = self._initial_width
        self._jaw_command_direction = 'closing'
        self._tcp_reference = live.tcp.copy()
        self._last_arm = self._last_jaw = None
        sample, rotation = self.feedback.read_initial(self._read_sample)
        self._jaw_command_width_m = sample.gripper_width_m
        current = replace(live, state=self._last_arm, tcp=sample.tcp_base_m, rotation=rotation)
        self.arm.require_same_start(live, current)
        self._require_initial_jaw_still(self._last_jaw, '起始帧采集期间')
        return sample, rotation, self._last_arm.T_base_flange @ self.limits.T_flange_tcp

    def start_clock(self, sample):
        self._tcp_reference = sample.tcp_base_m.copy()
        self.feedback.start(sample.timestamp_s)
        return replace(sample, tcp_reference_base_m=self._tcp_reference)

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
        settled = (
            jaw.timestamp_s - self._jaw_sent_at >= JAW_POSITION_ACK_SETTLE_S
            and previous is not None
            and self._jaw_sent_at < previous.timestamp_s < jaw.timestamp_s
            and previous.mode == jaw.mode
            and abs(jaw.opening_raw - previous.opening_raw) <= 2
        )
        if settled:
            self._emit(
                'jaw_position_settled_in_tolerance',
                raw=jaw.opening_raw,
                requested_width_m=self._jaw_command_width_m,
                measured_width_m=width,
            )
        return settled

    def _check_grip_feedback(self, jaw):
        if self._force_pick_at is not None:
            if self.gripper.has_grip(jaw):
                self._force_pick_at = None
                self._grip_verified = True
                self._emit('grip_verified', opening_raw=jaw.opening_raw, force_g=jaw.force_g)
                return True
            elif jaw.mode == 2 and jaw.opening_raw == self.gripper_limits.empty_closed_feedback_raw:
                raise MotionSafetyError('力控闭合到达空爪停点，方块未夹住')
            elif jaw.timestamp_s - self._force_pick_at >= self.gripper_limits.completion_timeout_s:
                raise HardwareTimeout('力控闭合未获得现场验收的夹距和力回读')
        if not self._grip_verified:
            return False
        if self.gripper.has_grip(jaw):
            if self._grip_loss_at is not None:
                self._emit(
                    'grip_force_recovered',
                    recovery_s=jaw.timestamp_s - self._grip_loss_at,
                    opening_raw=jaw.opening_raw,
                    force_g=jaw.force_g,
                )
            self._grip_loss_at = None
            return True

        lo, hi = self.gripper_limits.held_feedback_raw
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
        if self._reach_floor_m is not None or self._force_grip_gate is None or self._grip_verified:
            return False
        return self._force_pick_at is not None or self._force_grip_gate(tcp, self._width_m, requested_width)

    def _read_sample(self, *, ik_fraction, cycle, release_s=None):
        started = monotonic()
        state = self.feedback.read('机械臂状态', self.arm.read_state)
        tcp, rotation = self.arm._check_motion_state(
            state, self._start.joint_low, self._start.joint_high, self._start.controller_tool, check_workspace=False
        )
        checked = _feedback_workspace_point(self.limits, tcp)
        self._require_site_point(checked, '实测 TCP')
        if checked is not tcp:
            self._emit('tcp_floor_readback_tolerance', tcp_base_m=tcp.tolist())
        if not np.allclose(rotation, self._start.rotation, atol=0.005, rtol=0):
            raise MotionSafetyError('PPO 执行中检测到腕姿变化')
        if self._reach_floor_m is not None and tcp[2] < self._reach_floor_m - HANDOFF_TOLERANCE_M:
            raise MotionSafetyError('Reach 实测 TCP 低于预夹取交接高度')
        self._speed.observe(state, tcp)
        tcp_velocity = np.zeros(3)
        tcp_delta = joint_delta = None
        if self._last_arm is not None:
            dt_arm = state.timestamp_s - self._last_arm.timestamp_s
            last_tcp = self._last_arm.T_base_flange @ self.limits.T_flange_tcp
            tcp_delta = tcp - last_tcp[:3, 3]
            tcp_velocity = tcp_delta / dt_arm
            joint_delta = state.joint_deg - self._last_arm.joint_deg
        jaw_started = monotonic()
        if jaw_started >= state.request_start_s + self._period:
            raise MissedFeedback('机械臂读回已用完整控制周期')
        jaw = self.feedback.read('夹爪状态', self._read_jaw)
        received = monotonic()
        grip_contact = self._check_grip_feedback(jaw)
        direction = {4: 'closing', 5: 'opening', 6: 'closing'}.get(jaw.mode, self._jaw_command_direction)
        width = self.gaps.gap_from_feedback(jaw.opening_raw, direction)
        if width > MAX_WIDTH:
            raise MotionSafetyError('实测夹距超出策略装配覆盖范围')
        if self._jaw_sent_at is not None:
            if self._jaw_position_complete(jaw, width):
                self._jaw_sent_at = None
            elif jaw.timestamp_s - self._jaw_sent_at >= self.gripper_limits.completion_timeout_s:
                raise HardwareTimeout('夹爪位置指令未确认到位或力控停止')
        elif self._force_pick_at is None and jaw.mode in (4, 5):
            raise MotionSafetyError('检测到 PPO 会话以外的夹爪运动')
        if self._reach_floor_m is not None:
            self._require_initial_jaw_still(jaw, 'Reach 阶段')
        width_velocity = 0.0
        width_delta = None
        if self._last_jaw is not None:
            dt_jaw = jaw.timestamp_s - self._last_jaw.timestamp_s
            if dt_jaw <= 0:
                raise HardwareTimeout('夹爪回读时间倒序')
            last_width = self.gaps.gap_from_feedback(self._last_jaw.opening_raw, direction)
            width_delta = width - last_width
            width_velocity = width_delta / dt_jaw
        pair_span = received - state.request_start_s
        skew = jaw.timestamp_s - state.timestamp_s
        if skew < 0:
            raise HardwareTimeout('臂爪回读时间倒序')
        if pair_span > self._period or skew > self._period / 2:
            raise MissedFeedback(f'臂爪配对用时 {pair_span * 1000:.1f} ms，' f'时间中点差 {skew * 1000:.1f} ms')
        trajectory = self.feedback.read('控制器轨迹', self.arm.read_trajectory)
        self._check_pending_arm(tcp, trajectory)
        self._check_collision_stage()
        ready_s = monotonic()
        stamp = self.feedback.publish(
            started_s=started, ready_s=ready_s, release_s=release_s, request_start_s=state.request_start_s
        )
        self._last_arm_latency_s = state.request_end_s - state.request_start_s
        self._jaw_read_latency_s = received - jaw_started
        self._last_arm, self._last_jaw = state, jaw
        self._last_trajectory = trajectory
        self._width_m = width
        self._emit(
            'feedback',
            cycle=cycle,
            release_s=release_s,
            sample_timestamp_s=stamp,
            timing_error_s=stamp - release_s if release_s is not None else None,
            arm_request_window_s=[state.request_start_s, state.request_end_s],
            jaw_request_window_s=[jaw_started, received],
            pair_latency_s=pair_span,
            arm_latency_s=self._last_arm_latency_s,
            jaw_latency_s=self._jaw_read_latency_s,
            midpoint_skew_s=skew,
            tcp_base_m=tcp.tolist(),
            tcp_velocity_base_m_s=tcp_velocity.tolist(),
            tcp_reference_base_m=self._tcp_reference.tolist(),
            joint_deg=state.joint_deg.tolist(),
            tcp_delta_base_m=tcp_delta.tolist() if tcp_delta is not None else None,
            joint_delta_deg=joint_delta.tolist() if joint_delta is not None else None,
            gripper_delta_m=width_delta,
            arm_error_codes=state.error_codes,
            gripper_width_m=width,
            jaw_reference_m=self._jaw_reference,
            jaw_mode=jaw.mode,
            gripper_width_velocity_m_s=width_velocity,
            jaw_force_g=jaw.force_g,
            jaw_online=jaw.online,
            jaw_enabled=jaw.enabled,
            jaw_temperature_c=jaw.temperature_c,
            jaw_error=jaw.error,
            jaw_opening_raw=jaw.opening_raw,
            grip_contact=grip_contact,
            ik_fraction=ik_fraction,
            trajectory=trajectory,
        )
        return (
            CartesianFeedback(
                stamp,
                tcp,
                tcp_velocity,
                width,
                width_velocity,
                self._jaw_reference,
                self._tcp_reference,
                ik_fraction,
                grip_contact=grip_contact,
            ),
            rotation,
        )

    def _check_collision_stage(self):
        if monotonic() - self._collision_checked_s < COLLISION_STAGE_CHECK_PERIOD_S:
            return
        if self.feedback.read('碰撞保护等级', self.arm.read_collision_stage) != self._collision_stage:
            raise MotionSafetyError('PPO 碰撞保护等级变化')
        self._collision_checked_s = monotonic()

    def _check_pending_arm(self, actual, trajectory):
        if trajectory not in (0, 2) or (self._pending is None and trajectory):
            raise MotionSafetyError('出现 PPO 会话以外的控制器轨迹')
        if self._pending is None:
            return
        start, target, _, began = self._pending
        delta = target - start
        closest = start + delta * np.clip((actual - start) @ delta / (delta @ delta), 0.0, 1.0)
        if np.linalg.norm(actual - closest) > self.limits.max_path_error_m:
            raise MotionSafetyError('实测 TCP 偏离 PPO 直线段')
        error = np.linalg.norm(actual - target)
        age = monotonic() - began
        settled = False
        if trajectory == 0 and self._last_trajectory == 0 and self._last_arm is not None and age >= 0.30:
            previous = (self._last_arm.T_base_flange @ self.limits.T_flange_tcp)[:3, 3]
            settled = np.linalg.norm(actual - previous) <= TCP_MIN_TARGET_CHANGE_M
        if trajectory == 0 and (error <= 0.0001 or (settled and error <= TCP_SETTLED_SEGMENT_ERROR_M)):
            self._pending = None
            if error > 0.0001:
                self._emit('arm_segment_settled', tracking_error_m=float(error), tcp_base_m=actual.tolist())
        elif age >= self.limits.completion_timeout_s:
            raise HardwareTimeout('PPO 直线段到位超时')

    def _jaw_command(self, requested_width):
        if not np.isfinite(requested_width):
            raise MotionSafetyError('PPO 夹距不是有限米值')
        margin = self._jaw_margin
        if not margin <= requested_width <= MAX_WIDTH - margin:
            raise MotionSafetyError('PPO 夹距超出检查点开口范围')
        if self._jaw_sent_at is not None:
            return None, self._jaw_command_width_m, self._jaw_command_direction, 'gripper_in_flight'
        # 连续参考保留策略增量。硬件只接收相对实测开口的一小段位置目标。
        delta_limit = self._jaw_step
        target = float(np.clip(requested_width, self._width_m - delta_limit, self._width_m + delta_limit))
        target = float(np.clip(target, margin, MAX_WIDTH - margin))
        direction = 'opening' if target > self._width_m else 'closing'
        raw = self.gaps.command_for_gap(target, direction)
        applied = self.gaps.gap_from_command(raw, direction)
        change_m = abs(applied - self._width_m)
        if change_m > delta_limit + 0.00015:
            raise MotionSafetyError('量化夹距超出现场行程或单周期位移限制')
        force_stopped = self._last_jaw.mode == 6 and direction == 'closing'
        if raw == self._jaw_raw or change_m <= JAW_POSITION_TOLERANCE_M or force_stopped:
            reason = 'gripper_force_stop' if force_stopped else 'gripper_below_position_resolution'
            return None, self._jaw_command_width_m, direction, reason
        reason = 'gripper_step_limited' if requested_width != target else None
        return raw, applied, direction, reason

    def _geometry_rejection(self, start, target, jaw_width_m):
        return self._scene.segment_rejection(start, target, self._width_m, jaw_width_m)

    def _linear_target(self, actual, candidate, joints, jaw_width):
        if self._pending is not None:
            return None, None, 0.0, 'arm_in_flight'
        if np.linalg.norm(candidate - self._tcp_reference) < 1e-6:
            return None, None, 1.0, None
        kin, base = self._scene.kinematics, self._scene.base_position
        lower, upper = np.deg2rad((self._start.joint_low, self._start.joint_high))
        motion = self.limits
        checked_actual = _feedback_workspace_point(motion, actual)
        origin = actual if checked_actual is not actual else self._tcp_reference
        region_targets = []
        for region in self._regions:
            if not self._region_contains(region, checked_actual):
                continue
            low = np.asarray(region.workspace_min_m) + TCP_BOUNDARY_CLEARANCE_M
            high = np.asarray(region.workspace_max_m) - TCP_BOUNDARY_CLEARANCE_M
            low[2] = max(low[2], motion.workspace_min_m[2] + TCP_FLOOR_COMMAND_CLEARANCE_M)
            if self._reach_floor_m is not None:
                low[2] = max(low[2], self._reach_floor_m)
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
            reduction = 'workspace_limited' if not np.array_equal(candidate, bounded) else None
            for index in range(8):
                fraction = 0.5**index
                target = origin + fraction * delta
                distance = np.linalg.norm(target - actual)
                if distance > self._tcp_step:
                    reason = reduction = 'tcp_step_limit'
                    continue
                if not self._region_contains(region, target):
                    reason = reduction = 'workspace_limit'
                    continue
                if self._reach_floor_m is not None and target[2] < self._reach_floor_m - 1e-9:
                    reason = reduction = 'pregrasp_floor_limit'
                    continue
                if distance < 1e-6 or np.linalg.norm(target - origin) < TCP_MIN_TARGET_CHANGE_M:
                    break
                motion.require_segment(checked_actual, target)
                solved = kin.solve_ik(
                    target + base,
                    joints,
                    self._start.rotation,
                    max_iterations=20,
                    max_step=0.02,
                    position_tolerance=2e-6,
                )
                reason = 'joint_limit_or_ik'
                if (
                    not solved.success
                    or np.max(abs(solved.q - joints)) > self._joint_step
                    or not np.all((lower <= solved.q) & (solved.q <= upper))
                ):
                    reduction = reason
                    continue
                collision = self._geometry_rejection(joints, solved.q, jaw_width)
                if collision is not None:
                    reason = reduction = collision
                    continue
                applied = np.linalg.norm(target - self._tcp_reference)
                requested = np.linalg.norm(candidate - self._tcp_reference)
                fraction = min(1.0, float(applied / requested))
                return target, solved.q, fraction, reduction
        return None, None, 0.0, reason

    def advance(self, *, cycle, scheduled_s, tcp_candidate_base_m, jaw_target_m):
        """接收 Base TCP 绝对目标和夹距（m），返回新一槽的实测反馈。"""
        self.arm.require_motion_enabled()
        if (
            self._stopped
            or self.feedback.needs_resync
            or cycle != self.feedback.cycle
            or abs(scheduled_s - self.feedback.scheduled_s) > 1e-8
        ):
            raise MotionSafetyError('PPO 周期或通信状态不连续')
        candidate = np.asarray(tcp_candidate_base_m, dtype=float)
        if candidate.shape != (3,) or not np.isfinite(candidate).all():
            raise MotionSafetyError('策略 TCP 请求须为有限的 Base 三轴坐标')
        read_lead_s, send_until = self.feedback.send_window(self._last_arm.request_start_s)
        if monotonic() >= send_until:
            self._emit('command_deferred', cycle=cycle, reason='feedback_budget')
            return self.feedback.read_next(self._read_sample, read_lead_s, 0.0)

        actual = (self._last_arm.T_base_flange @ self.limits.T_flange_tcp)[:3, 3]
        joints = np.deg2rad(self._last_arm.joint_deg)
        base = self._scene.base_position
        position, rotation = self._scene.kinematics.fk(joints)
        if np.linalg.norm(position - base - actual) > 0.001 or not np.allclose(
            rotation, self._start.rotation, atol=0.005, rtol=0
        ):
            raise MotionSafetyError('实机关节与碰撞模型的 FK 不一致')
        unsafe = self._geometry_rejection(joints, joints, self._width_m)
        if unsafe is not None:
            raise MotionSafetyError(f'实测臂爪位置触发工位几何保护 · {unsafe}')

        margin = self._jaw_margin
        if not np.isfinite(jaw_target_m) or not margin <= jaw_target_m <= MAX_WIDTH - margin:
            raise MotionSafetyError('策略夹距超出检查点的米制开口范围')
        jaw_latency_s = max(0.008, self._jaw_command_latency_s, self._jaw_read_latency_s)
        if self._requires_force_pick(actual, jaw_target_m):
            if (
                self._force_pick_at is None
                and self._pending is None
                and self._jaw_sent_at is None
                and monotonic() + jaw_latency_s < send_until
            ):
                collision = self._geometry_rejection(joints, joints, 0.0)
                if collision is not None:
                    raise MotionSafetyError(f'夹指闭合范围触发工位保护 · {collision}')
                self._jaw_sent = True
                self._force_pick_at = monotonic()
                self._emit(
                    'force_pick',
                    cycle=cycle,
                    continuous=True,
                    speed_raw=self.gripper_limits.close_speed_raw,
                    force_raw=self.gripper_limits.close_force_raw,
                    reason='force_grip_window',
                )
                self.gripper._send_force_pick()
                self._emit('jaw_ack', cycle=cycle, latency_s=monotonic() - self._force_pick_at)
            else:
                self._emit('command_deferred', cycle=cycle, reason='force_pick_waiting_for_motion_or_feedback_budget')
            self._jaw_reference = jaw_target_m
            return self.feedback.read_next(self._read_sample, read_lead_s, 0.0)
        if self._grip_loss_at is not None:
            self._emit('command_deferred', cycle=cycle, reason='awaiting_grip_confirmation')
            return self.feedback.read_next(self._read_sample, read_lead_s, 0.0)
        if self._reach_floor_m is not None or self._grip_verified:
            raw, applied_width, direction = None, self._width_m, 'closing'
            jaw_reason = 'pregrasp_holds_jaw' if self._reach_floor_m is not None else 'force_hold_active'
        else:
            raw, applied_width, direction, jaw_reason = self._jaw_command(jaw_target_m)
        if jaw_reason is not None:
            self._emit('jaw_request_limited', cycle=cycle, reason=jaw_reason, candidate_width_m=applied_width)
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

        arm_latency_s = max(0.008, self._arm_command_latency_s, self._last_arm_latency_s)
        if target is not None:
            if monotonic() + arm_latency_s < send_until:
                pose = self._start.state.controller_pose_m_rad.copy()
                pose[:3] = target  # 已复核 Base / Grip_plus。
                sent_at = monotonic()
                self._pending = actual, target, target_joints, sent_at
                self._arm_sent = True
                self._emit(
                    'arm_command',
                    cycle=cycle,
                    target_tcp_base_m=target.tolist(),
                    controller_pose_m_rad=pose.tolist(),
                    speed_pct=self.speed_pct,
                )
                self.arm._send_linear_pose(pose, self.speed_pct)
                self._arm_command_latency_s = monotonic() - sent_at
                self._tcp_reference = target
                self._emit('arm_ack', cycle=cycle, latency_s=self._arm_command_latency_s)
            else:
                fraction = 0.0
                self._emit('command_deferred', cycle=cycle, device='arm', reason='feedback_budget')

        if jaw_collision is None and (raw is None or monotonic() + jaw_latency_s < send_until):
            if raw is not None:
                self._jaw_sent = True
                self._jaw_before_command = self._last_jaw
                self._jaw_sent_at = monotonic()
                self._jaw_raw = raw
                self._jaw_command_width_m = applied_width
                self._jaw_command_direction = direction
                self._emit(
                    'jaw_command', cycle=cycle, target_raw=raw, applied_width_m=applied_width, direction=direction
                )
                self.gripper._send_position(raw)
                self._jaw_command_latency_s = monotonic() - self._jaw_sent_at
                self._emit('jaw_ack', cycle=cycle, latency_s=self._jaw_command_latency_s)
            self._jaw_reference = jaw_target_m
        elif raw is not None:
            self._emit('command_deferred', cycle=cycle, device='gripper', reason='feedback_budget')
        return self.feedback.read_next(self._read_sample, read_lead_s, fraction)

    def stop_and_hold(self, reason, *, fault=False):
        self._stopped = True
        self._emit(
            'stop_requested', reason=reason, arm_motion_requested=self._arm_sent, jaw_motion_requested=self._jaw_sent
        )
        errors = []
        try:
            self.feedback.set_timeout(min(self.arm.timeout_ms, 500))
        except Exception as exc:
            errors.append(str(exc))
        if self._arm_sent and (self._pending is not None or fault):
            try:
                self.arm.stop_motion()
            except Exception as exc:
                errors.append(str(exc))
        if self._jaw_sent:
            try:
                # 停止下发后独立核对夹爪是否停稳。
                deadline = monotonic() + min(0.5, self.gripper_limits.completion_timeout_s)
                last_sent = max(self._jaw_sent_at or 0.0, self._force_pick_at or 0.0)
                stable = None
                while True:
                    if monotonic() >= deadline:
                        raise MotionSafetyError('夹爪尚未确认停稳')
                    jaw = self._read_jaw()
                    if jaw.mode in (4, 5) or jaw.timestamp_s - last_sent < JAW_POSITION_ACK_SETTLE_S:
                        stable = None
                    elif stable is None or jaw.mode != stable.mode or abs(jaw.opening_raw - stable.opening_raw) > 2:
                        stable = jaw
                    elif jaw.timestamp_s - stable.timestamp_s >= 0.10:
                        self._emit('jaw_stop_confirmed', opening_raw=jaw.opening_raw, mode=jaw.mode)
                        break
                    sleep(0.02)
            except Exception as exc:
                errors.append(str(exc))
        if self._arm_sent:
            try:
                deadline = monotonic() + min(0.5, self.limits.completion_timeout_s)
                while self.arm.read_trajectory() != 0:
                    if monotonic() >= deadline:
                        raise MotionSafetyError('控制器止停后仍有活动轨迹')
                    sleep(0.02)
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            self._emit('stop_unconfirmed', errors=errors)
            raise MotionSafetyError('止停未确认，请立即使用现场停止装置 · ' + ' · '.join(errors))
        self._emit('stop_confirmed')


def latency_distribution(values):
    if not values:
        return None
    return dict(
        p50_s=float(np.percentile(values, 50)), p95_s=float(np.percentile(values, 95)), max_s=float(max(values))
    )
