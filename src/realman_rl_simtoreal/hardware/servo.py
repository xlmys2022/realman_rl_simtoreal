"""臂爪同步反馈、笛卡尔伺服、回执核验和故障止停。"""

from collections import deque
from dataclasses import asdict, dataclass, replace
from time import monotonic, sleep

import mujoco
import numpy as np

from . import HardwareError, HardwareTimeout
from ..control import CartesianFeedback, MAX_WIDTH, rotation_matrix, rotation_vector, transform_wrench
from .arm import require_grip_plus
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


def task_pitch(tool):
    """绕局部通道切向的有符号倾角。消去 yaw 后由工具 X 轴求 Pitch。"""
    return float(np.arctan2(-tool[2, 0], np.linalg.norm(tool[:2, 0])))


class ToolForce:
    """以工具轴表达，测量点保持 SDK 原点。绝对偏置每回合只在无接触时估计。"""

    def __init__(self, site, report=None):
        self.site = site
        self.alpha = 1 - (1 - site.force['filter_alpha_50ms']) ** (site.period / 0.05)
        self.bias = None
        self.filtered = np.zeros(6)
        self.curve = np.zeros((5, 6))
        self.tare_offset = np.zeros(6)
        if report is not None:
            self.curve = np.array(report['offsets'], float)
            if (self.curve.shape != (5, 6) or not np.isfinite(self.curve).all() or self.curve[2].any()
                    or bool(self.curve.any()) != report.get('compensate_pitch')):
                raise MotionSafetyError('测力报告补偿曲线无效')

    def tare(self, samples, entry_tool=None):
        self.bias = np.median(samples, axis=0)
        self.filtered[:] = 0
        self.tare_offset = np.zeros(6) if entry_tool is None else self.offset(entry_tool)
        if entry_tool is not None:
            # 与五姿态报告使用相同的滤波，入口无接触时测本回合横向噪声。
            residual = np.asarray(samples)[:, 0] - self.bias[0]
            value = 0.
            for i, x in enumerate(residual):
                value += self.alpha * (x - value)
                residual[i] = value
            self.entry_lateral_p99 = float(np.percentile(abs(residual), 99))

    def offset(self, tool):
        pitch = np.rad2deg(task_pitch(tool))
        if abs(pitch) > 6.0 and self.curve.any():
            raise MotionSafetyError('实际 Pitch 超出补偿标定范围')
        return np.array([np.interp(pitch, [-6, -3, 0, 3, 6], axis) for axis in self.curve.T])

    def update(self, tool, external, *, compensate=True):
        if self.bias is None:
            raise MotionSafetyError('未采集无接触零偏')
        delta = external - self.bias
        if compensate:
            delta -= self.offset(tool) - self.tare_offset
        self.filtered += self.alpha * (delta - self.filtered)
        return delta, self.filtered.copy()

    def for_guide(self):
        # 接触状态机约定受阻为正 Fz。只换力矩参考点，不将工具轴误转到 Base。
        cfg = self.site.force
        # 绝对值模式仅在控制律中取 |Fz|，否则记录/旋转后的力矢量会失真。
        w = self.filtered.copy() if cfg['contact_sign'] == 'magnitude' else self.filtered * cfg['contact_sign']
        origin = cfg['measurement_origin_tcp_m']
        if origin is None:
            return w
        return transform_wrench(w, np.eye(3), np.asarray(origin) - self.site.geometry.tip_tcp)


@dataclass
class PoseSample:
    state: object
    tcp: np.ndarray
    rotation: np.ndarray
    jaw: object
    width: float
    channels: dict
    still: bool
    force_window: tuple


class TravelTimeout(HardwareTimeout):
    """仅表示接近段进展或到位等待超时，不用于通信故障。"""


class PoseStream:
    """持物透传和测力共用的单句柄循环。只读夹爪，任何发送异常均不重试。"""

    def __init__(self, arm, guard, initial_jaw, log):
        self.arm, self.guard, self.log = arm, guard, log
        self.site = site = guard.site
        self.period = site.period
        self.gripper = RealManGripper(arm)
        self.initial_jaw = initial_jaw
        self.travel_axis = None  # 仅对预检过的定姿直线分别限制沿程滞后和横向偏差
        self.snapshot = snap = guard.snapshot
        self.attempted = self.confirmed = self.fresh = False
        self.stop_requested = False
        self.force = ToolForce(site)
        self.contact = False
        self.frames = None
        self._reset_clock()
        self._set_reference(snap)

    def _reset_clock(self):
        limits = self.site.servo
        self.monitor = MotionSpeedMonitor(limits['contact_speed_m_s'], limits['joint_speed_deg_s'])
        self.last = self.next_read = self.overrun_start = None
        self.recent = deque(maxlen=1 + int(np.ceil(0.15 / self.period)))
        self.next_collision = 0.
        self.fresh = False
        self.last_sent = None
        self.last_force_change = None

    def _set_reference(self, snap):
        self.reference, self.orientation = snap.tcp.copy(), snap.rotation.copy()
        self.qref = np.deg2rad(snap.state.joint_deg)
        self.quat = np.empty(4)
        mujoco.mju_mat2Quat(self.quat, self.orientation.flatten())
        self.step = np.zeros(6)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.attempted:
            # 即使发送调用本身抛错也必须尝试止停。不能仅凭轨迹枚举确认透传已停止。
            try:
                if exc is not None:
                    self.request_stop()
                self.verify_stop()
                if exc is None and self.arm._connection.event_failure:
                    raise MotionSafetyError('止停时收到透传失败事件')
            except BaseException as stop_error:
                if exc is None:
                    try:
                        self.request_stop()
                    except Exception:
                        pass
                self.log.record('stop_unconfirmed', error=str(stop_error), original_error=str(exc))
                raise MotionSafetyError(f'止停未确认，请立即使用现场急停 · {stop_error} · {exc}') from stop_error

    def request_stop(self, *, pause=False):
        """停止下发，保留读回、过载检查和退出时的独立停稳确认。"""
        if self.stop_requested and (pause or not self.arm._paused):
            return
        self.confirmed = self.fresh = False
        start = monotonic()
        try:
            self.arm.stop_motion(pause=pause)
        except BaseException as error:
            self.log.record('stop_request_failed', latency_s=monotonic() - start, error=str(error))
            raise
        self.stop_requested = True
        # SDK 返回成功仅表示请求成功，机械臂是否停下由独立回读判断。
        self.log.record('stop_ack', latency_s=monotonic() - start)

    def _jaw_width(self, jaw):
        # 初始读数在人工确认前固定，避免逐帧更新基准掩盖缓慢滑移。
        return self.site.jaw_width(jaw, self.initial_jaw.opening_raw, self.initial_jaw.force_g)

    def verify_stop(self, *, pause=False):
        start = monotonic()
        timeout = 1.5
        deadline = start + timeout
        anchors = []
        first = trajectory = None
        previous = None
        quiet = best = 0.
        gap = False
        while monotonic() < deadline:
            state = self.arm.read_state()
            jaw = self.gripper.read_state()
            width = self._jaw_width(jaw)
            if any(state.error_codes):
                raise MotionSafetyError(f'止停时控制器报错 {state.error_codes}')
            if pause:
                self.guard.update(width)
                _, tool = self.guard.check(np.deg2rad(state.joint_deg), contact=self.contact, feedback=True)
                external = self.arm.read_force()[0]['tool_zero_force_data']
                self._check_load(external, *self.force.update(tool, external, compensate=self.contact))
                if self.arm._connection.event_failure:
                    raise MotionSafetyError('止停时收到透传失败事件')
            if first is None:
                first = state
                start_tcp = (state.T_base_flange @ self.site.motion.T_flange_tcp)[:3, 3]
            tcp = (state.T_base_flange @ self.site.motion.T_flange_tcp)[:3, 3]
            # 查询时间戳取收发中点，另检查回包实到时间，避免将通信空窗计入连续静止。
            now = monotonic()
            gap = previous is not None and (state.timestamp_s <= previous or now - previous > 0.1)
            if gap:
                anchors.clear()
            previous = state.timestamp_s
            # 每帧都是候选静止起点。一旦中间任一帧越限，该起点永久失效。
            # 保留更晚的合格起点，不能仅比较窗口首尾，也不能从头重新计时。
            change = None
            reset_joint = None
            if anchors:
                delta = abs(state.joint_deg - anchors[0].joint_deg)
                change = float(delta.max())
                if change > 0.015:
                    reset_joint = int(delta.argmax()) + 1
                anchors = [a for a in anchors if abs(state.joint_deg - a.joint_deg).max() <= 0.015]
            anchors.append(state)
            quiet = state.timestamp_s - anchors[0].timestamp_s
            trajectory = self.arm.read_trajectory() if quiet >= 0.15 and now < deadline else None
            end = monotonic()
            elapsed = end - start
            if trajectory is not None and end - state.timestamp_s > 0.1:
                gap = True
                anchors.clear()
                quiet = 0.
            self.log.record('stop_check', elapsed_s=elapsed, state_timestamp_s=state.timestamp_s,
                            joint_deg=state.joint_deg.tolist(),
                            reset_joint=reset_joint, feedback_gap=gap,
                            joint_from_first_deg=(state.joint_deg - first.joint_deg).tolist(),
                            tcp_from_first_mm=float(np.linalg.norm(tcp - start_tcp) * 1000),
                            tcp_error_mm=float(np.linalg.norm(tcp - self.reference) * 1000),
                            joint_delta_deg=change, quiet_s=quiet, trajectory=trajectory, jaw=asdict(jaw))
            if elapsed > timeout:
                break
            best = max(best, quiet)
            if quiet >= 0.15 and type(trajectory) is int and trajectory == 0:
                self.log.record('stop_confirmed', joint_deg=state.joint_deg.tolist())
                return state
            sleep(0.02)
        if gap:
            reason = '回读间断或时间戳异常'
        elif type(trajectory) is int:
            reason = f'轨迹状态仍为 {trajectory}' if trajectory != 0 else '轨迹回读超过验停期限'
        elif best >= 0.15:
            reason = '静止窗口内未取得有效的空闲轨迹回读'
        else:
            reason = f'期限内最长连续静止 {best:.3f}/0.15 秒'
        raise HardwareTimeout(f'{timeout:g} 秒内未确认止停 · {reason}')

    def confirm(self, action, details):
        self.arm.require_motion_enabled()
        if action == 'insert_held':
            self.site.require_insertion_stop()
        missing = self.site.missing(test=self.guard.frame is None)
        if missing:
            raise MotionSafetyError(f'持物运动缺少参数 {missing}')
        self.arm._confirm_motion(action, dict(**details, period_ms=self.period * 1000,
                                             tcp_outer_bounds_m=[self.site.motion.workspace_min_m,
                                                                 self.site.motion.workspace_max_m],
                                             max_speed_m_s=self.site.motion.max_linear_speed_m_s,
                                             angular_speed_deg_s=self.site.servo['angular_speed_deg_s']))
        self.arm.require_same_start(self.snapshot, self._checked_snapshot())
        self.arm._connection.set_receive_timeout(min(self.arm.timeout_ms, round(1000 * self.period)))
        self.confirmed = True

    def _checked_snapshot(self):
        frames = require_grip_plus(self.arm)
        if self.frames is not None and frames != self.frames:
            raise MotionSafetyError('暂停期间工具、负载或工作坐标系变化')
        self.frames = frames
        live = self.arm.motion_snapshot()
        if (live.collision_stage != self.snapshot.collision_stage
                or not np.array_equal(live.joint_low, self.snapshot.joint_low)
                or not np.array_equal(live.joint_high, self.snapshot.joint_high)):
            raise MotionSafetyError('现场确认期间控制器保护条件变化')
        self._jaw_width(self.gripper.read_state())
        return live

    def pause(self, reason):
        """停止透传并独立验停。已有的近桌止停始终维持只读。"""
        self.log.record('pause_requested', reason=reason)
        try:
            self.request_stop(pause=True)
            stopped = self.verify_stop(pause=True)
        except BaseException as error:
            # 禁止退出时再次验停覆盖第一次失败，当前连接保持锁定。
            self.arm._faulted = True
            self.attempted = False
            self.log.record('stop_unconfirmed', error=str(error), original_error=reason)
            raise MotionSafetyError(f'止停未确认，请立即使用现场急停 · {error} · {reason}') from error
        self._reset_clock()
        return stopped

    def read_paused(self, stopped):
        sample = self.read()
        if (not self.fresh or self.arm.read_trajectory() != 0
                or abs(sample.state.joint_deg - stopped.joint_deg).max() > 0.015):
            raise MotionSafetyError('暂停期间反馈异常或机械臂未保持静止')
        return sample

    def resume(self, stopped, *, target=None, read_only=False):
        live = self._checked_snapshot()
        if abs(live.state.joint_deg - stopped.joint_deg).max() > 0.015:
            raise MotionSafetyError('人工确认期间停点变化')
        if target is not None:
            self.guard.preview([target], start=np.deg2rad(live.state.joint_deg))
        self._reset_clock()
        sample = self.read_paused(stopped)
        self._set_reference(sample)
        self.travel_axis = None
        self.fresh = False
        if not read_only:
            self.arm._resume_pose_stream()
            self.stop_requested = False
            self.confirmed = True

    def read(self, *, guide=None):
        """迟到一拍仍交给上层检查近桌等保护，只有 fresh 的回读可用于发令。"""
        # 按采集顺序填充，同一帧出错时只记录已取得的数据，不补读、不使用上一帧。
        frame = dict(reference_m=self.reference.tolist(), reference_tool=self.orientation.tolist())
        try:
            return self._read(frame)
        except HardwareError as error:
            if 'arm_window_s' in frame:
                frame.setdefault('pair_latency_s', monotonic() - frame['arm_window_s'][0])
            if guide is not None:
                frame.update(**guide.status())
                if 'filtered_tool' in frame:
                    # 使用触发帧实测位姿及最近确认的侧块位置，不推进估计或控制器。
                    from ..insertion import Sensors
                    tcp, tool = self.guard.frame.to_task(np.array(frame['tcp_base_m']), np.array(frame['tool_base']))
                    est = self.guard.estimate
                    s = Sensors(tcp, tool, tcp, frame['width_m'], self.force.for_guide(),
                                est.centers, est.rotations, self.site.geometry)
                    frame.update(tip_task_m=s.tip.tolist(), gap_m=float(s.gap), margin_m=float(guide.margins(s).min()),
                                 depth_mm=float((s.geometry.height - s.highest) * 1000), push_force_n=s.push_force)
            self.log.record(frame.pop('event', 'feedback_trip'), error=str(error), **frame)
            raise

    def _read(self, frame):
        self.fresh = False
        if self.next_read is not None:
            sleep(max(0., self.next_read - monotonic()))
        start = monotonic()
        if self.next_read is not None and start - self.next_read > self.period / 2:
            raise HardwareTimeout('透传周期超时')
        self.next_read = start + self.period
        snap = self.snapshot
        state = self.arm.read_state()
        dt = None if self.last is None else state.timestamp_s - self.last.state.timestamp_s
        frame.update(state_timestamp_s=state.timestamp_s, dt_s=dt, joint_deg=state.joint_deg.tolist(),
                     arm_window_s=[state.request_start_s, state.request_end_s])
        tcp, tool = self.arm._check_motion_state(state, snap.joint_low, snap.joint_high, snap.controller_tool)
        frame.update(tcp_base_m=tcp.tolist(), tool_base=tool.tolist(), delta_base_m=(self.reference - tcp).tolist())
        channels, window = self.arm.read_force()
        frame.update(channels={k:v.tolist() for k,v in channels.items()}, force_window_s=window)
        external = channels['tool_zero_force_data']
        if self.last is None or not np.array_equal(external, self.last.channels['tool_zero_force_data']):
            self.last_force_change = start
        elif start - self.last_force_change >= 0.5:
            raise MotionSafetyError('工具系六维力连续 0.5 秒无变化')
        skew = sum(window) * 0.5 - state.timestamp_s
        frame['skew_s'] = skew
        if not 0 <= skew <= self.period / 2:
            raise HardwareTimeout(f'位姿与力回读时间差 {skew*1000:.1f} ms，允许 0～{self.period*500:g} ms')
        jaw_start = monotonic()
        jaw = self.gripper.read_state()
        jaw_latency = monotonic() - jaw_start
        frame.update(jaw=asdict(jaw), jaw_latency_s=jaw_latency)
        width = self._jaw_width(jaw)
        raw, filtered = self.force.update(tool, external, compensate=self.contact)
        frame.update(width_m=width, corrected_tool=raw.tolist(), filtered_tool=filtered.tolist())
        if start >= self.next_collision:
            if self.arm.read_collision_stage() != snap.collision_stage:
                raise MotionSafetyError('碰撞保护发生变化')
            self.next_collision = start + 0.25
        if self.arm._connection.event_failure:
            raise MotionSafetyError('透传期间收到轨迹失败事件')
        self.monitor.linear_limit_m_s = (self.site.motion.max_linear_speed_m_s if self.travel_axis is not None
                                         else self.site.servo['contact_speed_m_s'])
        try:
            self.monitor.observe(state, tcp)
        except MotionSafetyError:
            frame.update(event='speed_trip', speed_limit_m_s=self.monitor.linear_limit_m_s,
                         external_tool=external.tolist())
            raise
        finally:
            frame.update(speed_m_s=self.monitor.linear_speed_m_s, speed_window_s=self.monitor.span_s)
        self.guard.update(width)
        fk, rot = self.guard.check(np.deg2rad(state.joint_deg), contact=self.contact, feedback=True)
        if np.linalg.norm(tcp - fk) > 0.001 or np.linalg.norm(rotation_vector(rot, tool)) > 0.005:
            raise MotionSafetyError('碰撞模型与实测 TCP 不一致')
        lag, angular_lag = self.check_lag(tcp, tool, self.reference, self.orientation, feedback=frame)
        frame.update(lag_m=lag, angular_lag_deg=angular_lag,
                     along_lag_m=None if self.travel_axis is None else float((self.reference - tcp) @ self.travel_axis))
        still = False
        if self.last is not None:
            angle = np.linalg.norm(rotation_vector(tool, self.last.rotation))
            if not 0 < dt < self.period * 2:
                raise HardwareTimeout(f'透传反馈周期异常 · {1000*dt:.1f} ms')
            if angle > self.site.angular_speed * dt + 0.001:
                raise MotionSafetyError(f'实测角速度超限 · {np.rad2deg(angle/dt):.2f}/'
                                        f'{np.rad2deg(self.site.angular_speed):g}°/s')
            # 在短窗内评估停稳，避免把静止关节的量化跳动当成持续运动。
            anchor = self.recent[0]
            span = state.timestamp_s - anchor.state.timestamp_s
            still = (span >= 0.1 and np.linalg.norm(tcp - anchor.tcp) < 0.001 * span
                     and np.linalg.norm(rotation_vector(tool, anchor.rotation)) < 0.01 * span)
        sample = PoseSample(state, tcp, tool, jaw, width, channels, still, window)
        self.recent.append(sample)
        self.last = sample
        latency = monotonic() - start
        frame.update(pair_latency_s=latency, still=bool(still))
        self._check_load(external, raw, filtered)
        self.log.record('feedback', **frame)
        # 只容忍一次完整且通过保护的迟到回读。下一拍立即重新采集，绝不补发旧目标。
        if self.overrun_start is not None:
            span = monotonic() - self.overrun_start
            if latency >= self.period or span >= 2 * self.period:
                raise HardwareTimeout(f'透传回读未及时恢复 · 本帧 {1000*latency:.1f} ms，'
                                      f'两帧共 {1000*span:.1f} ms')
            self.log.record('feedback_recovered', elapsed_s=span)
            self.overrun_start = None
        elif latency >= self.period:
            if latency >= 1.5 * self.period:
                raise HardwareTimeout(f'透传回读超时 · {1000*latency:.1f}/{1500*self.period:g} ms')
            self.overrun_start = start
            self.log.record('feedback_overrun', latency_s=latency, jaw_latency_s=jaw_latency)
            return sample
        self.fresh = True
        return sample

    def _check_load(self, external, raw, filtered):
        limits = self.site.force
        for value in (external - self.force.bias, raw, filtered):
            force, torque = np.linalg.norm(value[:3]), np.linalg.norm(value[3:])
            if force >= limits['max_force_n'] or torque >= limits['max_torque_nm']:
                raise MotionSafetyError(f"持物外力或力矩超限 · {force:.2f}/{limits['max_force_n']:g} N，"
                                        f"{torque:.3f}/{limits['max_torque_nm']:g} N·m")

    def check_lag(self, p, r, target, tool, *, feedback=None):
        delta = target - p
        lag = float(np.linalg.norm(delta))
        turn = float(np.rad2deg(np.linalg.norm(rotation_vector(tool, r))))
        servo = self.site.servo
        limit = servo['contact_path_error_m'] if self.contact else self.site.motion.max_path_error_m
        along = None
        # 空程只扣除沿预检直线尚未走完的正向距离，插入时检查完整位置误差。
        if self.travel_axis is not None:
            along = max(0., delta @ self.travel_axis)
            delta = delta - along * self.travel_axis
        error = np.linalg.norm(delta)
        if along is not None and along > servo['approach_lead_m']:
            reason = f"空程沿线滞后 {along*1000:.2f}/{servo['approach_lead_m']*1000:g} mm"
        elif error > limit or turn > servo['max_angular_lag_deg']:
            reason = (f'透传路径误差 {error*1000:.2f}/{limit*1000:g} mm，'
                      f"角误差 {turn:.3f}/{servo['max_angular_lag_deg']:g}°")
        else:
            return lag, turn
        detail = dict(lag_m=lag, path_error_m=float(error), path_limit_m=limit, along_lag_m=along,
                      angular_lag_deg=turn, angular_limit_deg=servo['max_angular_lag_deg'])
        if self.guard.frame is not None:
            detail['delta_task_m'] = (self.guard.frame.axes.T @ (target - p)).tolist()
        if feedback is not None:
            feedback.update(event='lag_trip', source='feedback', **detail)
        else:
            # 候选指令尚未发送，按采样时间关联本周期完整 feedback。
            self.log.record('lag_trip', source='candidate', error=reason, **detail,
                            state_timestamp_s=self.last.state.timestamp_s if self.last else None,
                            tcp_base_m=p.tolist(), tool_base=r.tolist(), delta_base_m=(target - p).tolist(),
                            candidate_m=target.tolist(), candidate_tool=tool.tolist())
        raise MotionSafetyError(reason)

    def _smooth_step(self, dp, dr, step, *, approach_turn):
        approach_turn = approach_turn and not self.contact and self.guard.frame is not None
        turn = self.site.turn_rate(approach=approach_turn) * self.period
        angle = np.linalg.norm(dr)
        # 纯转向用五拍起步，剩余不足五拍时逐步减速，最后一步不超过剩余角度。
        turn_step = min(turn, max(turn / 5, angle / 5)) if approach_turn else turn
        scale = max(1., np.linalg.norm(dp) / step, angle / turn_step)
        request = np.r_[dp, dr] / scale
        change = request - self.step
        ramp = 5 if self.travel_axis is not None else 2
        turn_ramp = 5 if approach_turn else 2
        self.step += change / max(1., ramp * np.linalg.norm(change[:3]) / step,
                                  turn_ramp * np.linalg.norm(change[3:]) / turn)
        if self.contact and self.step[2] < request[2]:
            # 减压只立即接管 Z。保留横向和旋转的平滑，必要时一起缩短以满足合成步长。
            self.step[2] = request[2]
            xy = np.linalg.norm(self.step[:2])
            room = np.sqrt(max(0., step**2 - self.step[2]**2))
            if xy > room:
                self.step[:2] *= room / xy
                self.step[3:] *= room / xy
        if not self.contact:
            # 仅截断可能越过端点的分量，短行程的第一拍仍受平滑约束。
            if np.linalg.norm(self.step[:3]) > np.linalg.norm(dp):
                self.step[:3] = dp
            if np.linalg.norm(self.step[3:]) > angle:
                self.step[3:] = dr

    def send(self, dp, dr, *, approach_turn=False):
        if not self.confirmed or not self.fresh:
            raise MotionSafetyError('透传前必须确认并获取新鲜反馈')
        self.fresh = False
        site, sample = self.site, self.last
        # 上限用于保护。按与超速检查相同的实测速率调节进给，给低跟随追赶留出余量。
        cruise = site.servo['contact_cruise_m_s' if self.contact else 'approach_cruise_m_s']
        excess = max(0., self.monitor.linear_speed_m_s - cruise)
        speed = max(.5 * cruise, cruise - .5 * excess)
        step = min(site.motion.max_step_m, speed * self.period)
        self._smooth_step(dp, dr, step, approach_turn=approach_turn)
        # 按剩余跟随余量连续缩短单步，避免清零后反复起步。向已测位置收回的指令始终允许。
        lag = self.reference - sample.tcp
        if self.travel_axis is not None:
            before, after = lag @ self.travel_axis, (lag + self.step[:3]) @ self.travel_axis
            budget = 0.95 * site.servo['approach_lead_m']
        else:
            before, after = np.linalg.norm(lag), np.linalg.norm(lag + self.step[:3])
            budget = site.servo['contact_lead_m'] if self.contact else 0.95 * site.motion.max_path_error_m
        if after > max(before, budget):
            self.step *= max(0., budget - before) / (after - before)
        point = self.reference + self.step[:3]
        rotation = rotation_matrix(self.step[3:]) @ self.orientation
        self.check_lag(sample.tcp, sample.rotation, point, rotation)
        q = self.guard.solve(np.deg2rad(sample.state.joint_deg), (point, rotation), contact=self.contact, online=True)
        if np.rad2deg(abs(q - self.qref)).max() > site.servo['joint_speed_deg_s'] * self.period:
            raise MotionSafetyError('透传参考关节速度超限')
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.flatten())
        if quat @ self.quat < 0:
            quat *= -1
        pose = np.r_[point, quat]
        # 周期前段读反馈和求解，固定时隙下发。计算偏晚时不压缩下一帧追赶。
        slot = self.next_read - 0.35 * self.period
        if self.last_sent is not None:
            slot = max(slot, self.last_sent + self.period)
        sleep(max(0., slot - monotonic()))
        now = monotonic()
        if now >= self.next_read or now - sample.state.request_start_s >= self.period:
            raise HardwareTimeout('透传目标计算超时，拒绝过期指令')
        interval = None if self.last_sent is None else now - self.last_sent
        turn_deg = float(np.rad2deg(np.linalg.norm(self.step[3:])))
        self.log.record('pose_command', pose_base_wxyz=pose.tolist(), interval_s=interval,
                        turn_step_deg=turn_deg, turn_command_deg_s=turn_deg / interval if interval else None)
        self.attempted = True
        self.arm._send_pose(pose)
        self.log.record('arm_ack', latency_s=monotonic() - now)
        self.last_sent = now
        self.reference, self.orientation, self.quat, self.qref = point, rotation, quat, q
        if monotonic() >= self.next_read:
            raise HardwareTimeout('透传发送超时')
        # 偶发慢回读时整体后移下一帧，不压缩发令间隔，也不放宽本帧新鲜度检查。
        self.next_read = max(self.next_read, now + 0.35 * self.period)

    def move(self, target):
        """按实测进展监控行程。参考到达终点后才开始计停稳时间。"""
        position, rotation = target
        delta = position - self.reference
        distance = np.linalg.norm(delta)
        approach_turn = self.guard.frame is not None and not self.contact and distance <= 1e-6
        if (self.guard.frame is not None and not self.contact and distance > 1e-6
                and np.linalg.norm(rotation_vector(rotation, self.orientation)) < 1e-5):
            self.travel_axis = delta / distance
        progress = monotonic()
        best_distance = best_angle = np.inf
        arrived = settled = None
        while True:
            sample = self.read()
            if not self.fresh:
                settled = None
                continue
            now = monotonic()
            dp = position - self.reference
            dr = rotation_vector(rotation, self.orientation)
            left = np.linalg.norm(dp)
            error = np.linalg.norm(position - sample.tcp)
            angle = np.linalg.norm(rotation_vector(rotation, sample.rotation))
            if left < 1e-6 and np.linalg.norm(dr) < 1e-5:
                if arrived is None:
                    arrived = now
                if now - arrived > 5.:
                    raise TravelTimeout(f'参考已到终点，5 秒未停稳 · 位置误差 {1000*error:.2f} mm，'
                                        f'角误差 {np.rad2deg(angle):.3f}°，静止={sample.still}')
            else:
                if error < best_distance - .0002:
                    best_distance, progress = error, now
                if angle < best_angle - np.deg2rad(.1):
                    best_angle, progress = angle, now
                if now - progress > 5.:
                    raise TravelTimeout(f'透传行程 5 秒无进展 · 指令剩余 {1000*left:.2f} mm，'
                                        f'实测剩余 {1000*error:.2f} mm，{np.rad2deg(angle):.3f}°')
                if self.travel_axis is not None and left > .00015:
                    dp = dp * max(.18, .00015 / left)  # 距端点约 6.7 mm 起平滑减速
            tolerance = .0006 if self.travel_axis is not None else .00035
            if arrived is not None and sample.still and error < tolerance and angle < .002:
                if settled is None:
                    settled = sample.state.timestamp_s
                if sample.state.timestamp_s - settled >= 0.35:
                    self.step[:] = 0
                    self.last_sent = None
                    self.travel_axis = None
                    return
            else:
                settled = None
            self.send(dp, dr, approach_turn=approach_turn)

    def stationary(self, seconds):
        rows = [self.read() for _ in range(round(seconds / self.period))]
        if (np.linalg.norm(np.ptp([x.tcp for x in rows], axis=0)) > 0.00025
                or np.ptp([x.state.joint_deg for x in rows], axis=0).max() > 0.1):
            raise MotionSafetyError('测力期间未保持静止')
        return rows

    def baseline(self, *, entry=False):
        if not entry:
            self.force.tare([self.arm.read_force()[0]['tool_zero_force_data'] for _ in range(5)])
        samples = self.stationary(2.)
        values = np.array([x.channels['tool_zero_force_data'] for x in samples])
        bias = np.median(values, axis=0)
        error = abs(values - bias)
        if np.percentile(error[:, 2], 99) >= self.site.force['onset_n']:
            raise MotionSafetyError('静止轴向力噪声超过柔顺阈值')
        self.force.tare(values, samples[-1].rotation if entry else None)
        self.log.record('tare', entry=entry, tool_bias=bias.tolist())
        return values


def force_signature(site):
    return dict(period_s=site.period, alpha=site.force['filter_alpha_50ms'],
                peg_m=list(site.geometry.peg), tip_tcp_m=list(site.geometry.tip_tcp),
                held_feedback_raw=site.grip['held_feedback_raw'], held_force_g=site.grip['held_force_g'],
                max_force_n=site.force['max_force_n'], max_torque_nm=site.force['max_torque_nm'],
                calibration=site.calibration.checksum())


def force_settings(site, report):
    """核对无接触测力条件。偏置和漂移在 SDK 工具系测得，先补偿，再按需换力矩参考点。"""
    from ..insertion import ContactSettings

    f = site.force
    if not isinstance(report.get('signature'), dict):
        raise MotionSafetyError('测力报告缺少采集条件')
    signature = report['signature'].copy()
    expected = force_signature(site)
    # 同一预夹持下，底面 Z 重标定不改变工具系记录。保留原报告，仍核对横向装夹和其余条件。
    tip = signature.pop('tip_tcp_m', None)
    current = expected.pop('tip_tcp_m')
    if (not isinstance(tip, list) or len(tip) != 3 or tip[:2] != current[:2]
            or type(tip[2]) not in (float, int) or not 0 < tip[2] < site.geometry.peg[2]):
        raise MotionSafetyError('测力报告的 tip_tcp_m 无效或横向装夹偏移不一致')
    # 兼容在更窄的夹持窗口下通过的报告。实际夹持仍按本回合的初值和实时反馈检查。
    for key in ('held_feedback_raw', 'held_force_g'):
        tested, allowed = signature.pop(key, None), expected.pop(key)
        if (not isinstance(tested, list) or len(tested) != 2 or any(type(x) is not int for x in tested)
                or allowed is None or not allowed[0] <= tested[0] <= tested[1] <= allowed[1]):
            raise MotionSafetyError(f'测力报告夹持范围与当前装夹不符 · {key}')
    if (report.get('status') != 'force_test_passed' or report.get('failures') != []
            or signature != expected
            or report.get('pitch_grid_deg') != [-6, -3, 0, 3, 6]
            or report.get('angles_deg') != [0, 3, -3, 6, -6, 'return']):
        raise MotionSafetyError('需要当前夹持和周期下通过的五姿态测力报告')
    lateral = max(f['lateral_n'], float(report['recommended_lateral_n']))
    if (not 0 < report['recommended_lateral_n'] < f['stuck_n'] or lateral >= f['stuck_n']
            or not 0 <= report['axial_noise_n'] < f['onset_n']
            or max(f['relief_n'], f['stuck_n']) >= f['max_force_n']):
        raise MotionSafetyError('噪声、接触判据与过载限值未分离')
    magnitude = f['contact_sign'] == 'magnitude'
    step = min(site.motion.max_step_m, site.period * site.servo['contact_cruise_m_s'])
    # 只使用标定网格内的五个姿态。旧报告缺少噪声统计时只启用原强接触分支。
    noise = [p['filtered_p99'][0] for p in report.get('poses', [])
             if p.get('angle_deg') in report['pitch_grid_deg'] and p.get('filtered_p99')]
    light = max(ContactSettings.light_push_n, max(noise)) if len(noise) == 5 and np.isfinite(noise).all() else lateral
    return ContactSettings(lateral, f['onset_n'], f['edge_n'], f['trim_n'], f['stuck_n'], f['relief_n'],
                           light_push_n=light, boundary_reserve_m=site.servo['boundary_reserve_m'],
                           max_push_m=site.servo['max_push_m'],
                           magnitude_only=magnitude, period_s=site.period,
                           moment_arm_m=None if magnitude or f['measurement_origin_tcp_m'] is None else 0.,
                           push_step_m=min(0.00045, step), axial_step_m=step)
