"""真机 Reach 到 Lift 的交接、持物插入、人工确认与运行记录。"""

import json
import select
import sys
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import mujoco
import numpy as np

from . import DEFAULT_SCENE, MODELS, REALMAN_TABLETOP, REAL_DATA, file_sha256
from .control import (
    CartesianFeedback, Kinematics, OBSERVATION_POSE, limit_tcp_request, project_tcp_reference,
    rotation_matrix, rotation_vector, transform_wrench,
)
from .hardware import HardwareTimeout
from .hardware.arm import RealManArm, add_arm_arguments, require_grip_plus
from .hardware.camera import RealSenseCamera
from .hardware.gripper import RealManGripper, load_gripper_calibration
from .hardware.safety import InsertionGuard, MotionLimits, MotionSafetyError, WorkcellCollision
from .hardware.servo import (
    PoseStream, ToolForce, TravelTimeout, force_settings,
    HANDOFF_TOLERANCE_M,
    PlanarWorkspace,
    RealManCartesianServo,
    guard_cartesian_feedback,
    latency_distribution,
)
from .insertion import BOTTOM_BAND, BOTTOM_TARGET, INSERTION_VERSION, ContactGuide, DOWN, Sensors, boundary_margin, combine
from .lift import JAW_WIDTH_SCALE_M, LiftConfig, VisualPolicyObserver, decode_cartesian_action, make_visual_tracker
from .preflight import (
    INSERTION_PROFILE, InsertionSite, UnstableObservation, observe_insertion,
    START_GAP_TOLERANCE_M,
    assess_policy_target,
    assess_policy_waypoints,
    capture_policy_target,
    collect_ppo_preflight,
    combined_ppo_site,
    grasp_site,
    measure_stopped_lift,
    motion_limits,
    plan_ppo_start,
    prepare_ppo_start,
    read_site,
    release_ppo_jaw_at_table,
    require_policy_camera,
    validate_observation_setup,
    validate_ppo_site,
)
from .reach import encode_reach
from .simulation import TabletopModel
from .vision import RgbdFrame, load_calibration

DEFAULT_PPO_CHECKPOINT = MODELS / 'lift/model.zip'
DEFAULT_REACH_CHECKPOINT = MODELS / 'reach/model.zip'
DEFAULT_PPO_RUN_DIR = REAL_DATA / 'runs'


class RunLog:
    def __init__(self, root):
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        self.directory = Path(mkdtemp(prefix=now.strftime('%Y%m%dT%H%M%SZ-'), dir=root))
        self.summary_path = self.directory / 'summary.json'
        self.summary = dict(schema=1, started_at_utc=now.isoformat(), status='running', stages=[])
        self._events = []

    def stage(self, name, **values):
        self.summary['stage'] = name
        self.summary['stages'].append(dict(stage=name, monotonic_s=monotonic(), **values))
        self._write_summary()

    def record(self, event, **values):
        # 实时循环只保留内存记录，止停后统一落盘。
        self._events.append(dict(event=event, stage=self.summary['stage'], monotonic_s=monotonic(), **values))

    def finish(self, status, *, trace_name="trace.jsonl", **values):
        trace = self.directory / trace_name
        with trace.open('w', encoding='utf-8') as stream:
            for row in self._events:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        counts = Counter(row['event'] for row in self._events)
        delays = dict(
            pair_latency=latency_distribution(
                [row['pair_latency_s'] for row in self._events if row['event'] == 'feedback']
            )
        )
        for key in ('arm', 'jaw'):
            delays[f'{key}_ack_latency'] = latency_distribution(
                [row['latency_s'] for row in self._events if row['event'] == f'{key}_ack']
            )
        if counts['pose_command']:
            for name, key in [('cycle_s', 'dt_s'), ('force_skew_s', 'skew_s'), ('send_interval_s', 'interval_s')]:
                delays[name] = latency_distribution([r[key] for r in self._events if r.get(key) is not None])
            for key in ('lag_m', 'angular_lag_deg'):
                delays['max_' + key] = max(r[key] for r in self._events if key in r and r.get('source') != 'candidate')
        self.summary.update(
            status=status,
            finished_at_utc=datetime.now(timezone.utc).isoformat(),
            events=dict(counts),
            **delays,
            **values,
        )
        self._write_summary()

    def _write_summary(self):
        temporary = self.directory / 'summary.tmp'
        temporary.write_text(json.dumps(self.summary, ensure_ascii=False, allow_nan=False, indent=2))
        temporary.replace(self.summary_path)


class RealPPOReach:
    """用现有 Reach 观测变换生成三轴请求，夹爪保持观察位开口。"""

    def __init__(self, checkpoint, observation_tcp_base_m, cartesian_config):
        from .policy import load_model
        self.checkpoint = Path(checkpoint).resolve()
        self.model, saved = load_model(self.checkpoint, 'reach')
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        environment = saved['environment']
        self.max_steps = environment['max_episode_steps']
        self.action_scale = environment['action_scale']
        self.target_radius = environment['target_radius']
        if (
            environment['control_period'] != cartesian_config.control_period
            or not 0 < self.action_scale <= 0.01
            or type(self.max_steps) is not int
            or self.max_steps < 1
            or not 0.001 < self.target_radius
        ):
            raise ValueError('真机 Reach 需要已训练的宽范围三轴目标条件 PPO 检查点')
        self.config = cartesian_config
        # 原环境和 RealMan Base 的 XYZ 同向。将固定观察位映射到 Reach 训练原点。
        home = Kinematics(mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE))).home_position
        self._observation_tcp = np.asarray(observation_tcp_base_m, dtype=float)
        self._source_offset = home - self._observation_tcp

    def check_target(self, target):
        distance = np.linalg.norm(target - self._observation_tcp)
        if not 0.002 < distance <= self.target_radius:
            raise ValueError('预夹取位须与默认观察位分离，且位于 Reach 检查点的目标半径内')

    def request(self, sample, target):
        """返回网络输出、训练 Box 裁剪和米制 TCP 候选，供伺服执行与日志复核。"""

        actual, reference = sample.tcp_base_m, sample.tcp_reference_base_m
        observation = encode_reach(actual, reference, target, self._source_offset)
        # 沿用 SB3 ActorCriticPolicy 的 predict 语义，一次前向同时取得原值与裁剪值。
        self.model.policy.set_training_mode(False)
        from .policy import deterministic_action
        raw = deterministic_action(self.model, observation)
        space = self.model.action_space
        action = np.clip(raw, space.low, space.high)
        if action.shape != (3,) or not np.isfinite(raw).all():
            raise ValueError('PPO Reach 动作须为有限的三轴增量')
        c = self.config
        delta = limit_tcp_request(
            action * self.action_scale,
            speed_limit_m_s=c.tcp_request_speed_limit_m_s,
            control_period_s=c.control_period,
        )
        # Reach 的下界是现场计算的预夹取高度，Z 不进入夹持阶段的空间。
        _, candidate, limited = project_tcp_reference(
            reference,
            actual,
            delta,
            smoothing=c.cartesian_smoothing,
            max_lag_m=c.max_reference_lag,
            workspace_low_m=(-np.inf, -np.inf, target[2]),
            workspace_high_m=(np.inf, np.inf, np.inf),
        )
        return dict(
            raw_action=raw.tolist(),
            action=action.tolist(),
            tcp_delta_base_m=delta.tolist(),
            tcp_candidate_base_m=candidate.tolist(),
            jaw_target_m=c.initial_width,
            pregrasp_floor_limited=limited,
        )


class RealVisualPolicyIO:
    """接收 Base/Grip_plus 配对的 RGB-D 与本体数据，用于离线或影子运行。

    RGB-D 可来自 RealCubeLocalizer 的对齐帧。TCP 参考、米制夹距及速度、IK 接受比例
    由调用端提供。当前原始开口反馈及单段直线 SDK 回执无法提供这些通道。
    """

    def __init__(self, config):
        self.config = config
        self.tracker = make_visual_tracker(config)
        self.observer = VisualPolicyObserver(config)

    def reset(self):
        self.tracker.reset()
        self.observer.reset()

    def ingest_frame(self, frame: RgbdFrame, *, reuse_detection=False):
        """加入已按实测标定变换到 Base 的对齐帧。时间戳与本体数据共用主机时钟。"""
        if not self.observer.needs_camera:
            return None
        if frame.depth_m.shape != (self.config.vision_height, self.config.vision_width) or not np.allclose(
            frame.intrinsics, REALMAN_TABLETOP.camera_intrinsics, atol=0.001, rtol=0
        ):
            raise ValueError('RGB-D stream does not match the calibrated D435 profile')
        if reuse_detection:
            measurement = self.tracker.measurement
            if (
                measurement is None
                or not self.tracker.visible
                or self.tracker.last_capture != frame.timestamp
                or measurement.timestamp != frame.timestamp
            ):
                raise ValueError('PPO 起始帧与当前检测未配对')
            # 策略以单帧开始，静止定位批次只用于核验，不提供初始速度。
            self.tracker.velocity.fill(0.0)
            return measurement
        if self.tracker.last_capture is not None and frame.timestamp <= self.tracker.last_capture:
            raise ValueError('RGB-D frame timestamps must increase')
        return self.tracker.update(frame)

    def observation(self, sample: CartesianFeedback):
        """用完整、同域的本体读数和未过期的跟踪估计构造 29 维输入。"""
        if not isinstance(sample, CartesianFeedback):
            raise ValueError('Complete SI proprioception is required before real policy inference')
        open_gap = REALMAN_TABLETOP.gripper_measured_open_gap_m
        if not (0 <= sample.gripper_width_m <= open_gap and 0 <= sample.jaw_reference_m <= open_gap):
            raise ValueError('Real gripper telemetry must use the measured gap range in metres')
        visual = None
        if self.observer.needs_camera:
            capture = self.tracker.last_capture
            if capture is None or capture > sample.timestamp_s:
                raise ValueError('Policy observation requires an earlier RGB-D frame in the same clock domain')
            visual = self.tracker.state(sample.timestamp_s)
            if visual['expired']:
                raise ValueError('RGB-D target expired; acquire a new valid observation')
        observation = self.observer.observe(sample, visual)
        if self.observer.visual_state['expired']:
            raise ValueError('Measured jaw opening no longer supports the grasp estimate')
        return observation

    def decode_action(self, action, previous_jaw_reference_m=None):
        """将动作解释成 Base 增量和米制开口请求。请求需经独立的执行保护与人工确认。"""
        if (
            previous_jaw_reference_m is None
            or not 0 <= previous_jaw_reference_m <= REALMAN_TABLETOP.gripper_measured_open_gap_m
        ):
            raise ValueError('Incremental jaw request requires a previous metric reference, not raw SDK feedback')
        request = decode_cartesian_action(action, self.config, previous_jaw_reference_m)
        return replace(
            request,
            tcp_delta_m=limit_tcp_request(
                request.tcp_delta_m,
                speed_limit_m_s=self.config.tcp_request_speed_limit_m_s,
                control_period_s=self.config.control_period,
            ),
        )


class RealPPOShadow:
    """用同源编解码跑一个回合。参考和 IK 反馈由调用端实际提供。"""

    def __init__(self, checkpoint, *, cycle_tolerance_s, max_skipped_cycles=0, control_period_s=None):
        from .policy import VisualReachGraspNetworks, load_model
        self.checkpoint = Path(checkpoint).resolve()
        self.model, saved = load_model(self.checkpoint, 'lift')
        self.config = LiftConfig(**saved['environment'])
        if (
            type(self.model.policy.mlp_extractor) is not VisualReachGraspNetworks
            or saved.get('scripted_task_actions') is not False
        ):
            raise ValueError('真机需要单帧 realman_transfer 纯 PPO 检查点')
        period = self.config.control_period if control_period_s is None else control_period_s
        if not self.config.control_period <= period <= self.config.vision_timeout:
            raise ValueError('真机控制周期须在训练周期与本体有效期之间')
        if not 0 <= cycle_tolerance_s < period / 2:
            raise ValueError('采样抖动限值必须小于半个策略周期')
        if max_skipped_cycles is None:
            slots = int((self.config.vision_timeout - 2 * cycle_tolerance_s) / period)
            max_skipped_cycles = min(2, max(0, slots - 1))
        if (
            type(max_skipped_cycles) is not int
            or max_skipped_cycles < 0
            or (max_skipped_cycles + 1) * period + 2 * cycle_tolerance_s > self.config.vision_timeout
        ):
            raise ValueError('允许跳过的反馈周期超出初始视觉估计的有效时间')
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        self.calibration = load_calibration()
        self.control_period_s = period
        self.cycle_tolerance_s = cycle_tolerance_s
        self.max_skipped_cycles = max_skipped_cycles

        scene = TabletopModel(self.config)
        base = scene.model.body('base_link')
        if base.parentid != 0 or not np.allclose(base.quat, [1.0, 0.0, 0.0, 0.0], atol=1e-12):
            raise ValueError('该场景需要显式的世界系到控制器 Base 变换')
        start = OBSERVATION_POSE
        self.start_tcp_base_m = np.asarray(start.tcp_m) - scene.base_position
        self.start_rotation_base = np.asarray(start.tool_rotation)
        self._workspace_low_m = np.asarray(self.config.workspace_low) - scene.base_position
        self._workspace_high_m = np.asarray(self.config.workspace_high) - scene.base_position
        self.interface = RealVisualPolicyIO(self.config)
        self.reset()

    def reset(self):
        self.interface.reset()
        self._epoch_s = None
        self._last_timestamp_s = None
        self._cycle = 0
        self._ended = False
        self._has_start_frame = False
        self._start_confirmed_by_sample = False
        self._start_position = self.start_tcp_base_m

    def prepare_start_frame(self, frame, *, reuse_detection=False):
        """在取首条实时本体样本前锁存已配对的检测，避免占用第一个控制周期。"""
        if self._epoch_s is not None or self._ended or self._has_start_frame:
            raise ValueError('开始新回合前需重置策略')
        if self.interface.ingest_frame(frame, reuse_detection=reuse_detection) is None:
            self._ended = True
            raise ValueError('首帧未检测到有效方块')
        self._has_start_frame = True

    def start(self, frame, sample, *, tcp_rotation_base, pregrasp_tcp_base_m=None):
        """用一个已配对的静止帧开启回合，返回第一条请求。"""
        if self._epoch_s is not None or self._ended:
            raise ValueError('开始新回合前需重置影子运行')
        rotation = np.asarray(tcp_rotation_base, dtype=float)
        if rotation.shape != (3, 3) or not np.allclose(rotation, self.start_rotation_base, atol=0.005, rtol=0):
            self._ended = True
            raise ValueError('起始腕姿与训练观察位不一致')
        if frame is not None:
            self.prepare_start_frame(frame)
        if not self._has_start_frame:
            self._ended = True
            raise ValueError('第一步需要配对的 RGB-D 帧')
        if pregrasp_tcp_base_m is not None:
            pregrasp = np.asarray(pregrasp_tcp_base_m, dtype=float)
            if pregrasp.shape != (3,) or not np.isfinite(pregrasp).all():
                raise ValueError('抬升策略需要有效的预夹取 TCP')
            self._start_position = pregrasp
        self._start_confirmed_by_sample = True
        return self.step(sample)

    def step(self, sample):
        """按固定时钟消费实测样本。真机可显式允许有限的缺测周期。"""
        if self._ended:
            raise ValueError('影子回合已结束，重新定位后再运行')
        try:
            if not isinstance(sample, CartesianFeedback):
                raise ValueError('影子运行需要同一 Base 下的实测 SI 样本和控制器参考')
            stamp = sample.timestamp_s
            if self._epoch_s is None:
                if not self._start_confirmed_by_sample:
                    raise ValueError('第一步需要配对的 RGB-D 与本体样本')
                if np.linalg.norm(sample.tcp_base_m - self._start_position) > 0.001:
                    pose = '训练观察位' if self._start_position is self.start_tcp_base_m else '预夹取交接位'
                    raise ValueError(f'首条 TCP 与{pose}相差超过 1 mm')
                if not np.isclose(sample.jaw_reference_m, self.config.initial_width, atol=1e-6, rtol=0):
                    raise ValueError('首条夹爪逻辑参考必须与检查点初始开口一致')
                self._epoch_s = stamp
            period = self.control_period_s
            cycle = round((stamp - self._epoch_s) / period)
            target_s = self._epoch_s + cycle * period
            elapsed = None if self._last_timestamp_s is None else stamp - self._last_timestamp_s
            if (
                not 0 <= cycle - self._cycle <= self.max_skipped_cycles
                or (elapsed is not None and elapsed <= 0.0)
                or abs(stamp - target_s) > self.cycle_tolerance_s + 1e-9
            ):
                raise ValueError('本体样本偏离策略固定时钟，重新定位后再运行')
            observer = self.interface.observer
            if cycle > self._cycle:
                if elapsed is None or elapsed > self.config.vision_timeout:
                    raise ValueError('本体样本间隔超出初始估计有效时间')
                # 缺测期间的持续夹持无法核验，从恢复后的新测量重新累计。
                observer.hold_s = 0.0
                observer.last_timestamp_s = stamp
            observation = self.interface.observation(sample)
            self._last_timestamp_s = stamp
            result = dict(
                cycle=cycle,
                timestamp_s=stamp,
                scheduled_s=target_s,
                timing_error_s=stamp - target_s,
                actual_step_dt_s=elapsed,
                estimate_hold_s=observer.hold_s,
                physical_success=None,
                estimate_base_m=observer.visual_state['position_m'].tolist(),
                policy_observation=observation.tolist(),
                motion_sent=False,
            )
            if observer.hold_s + 1e-9 >= self.config.hold_seconds + self.config.vision_hold_margin:
                self._ended = True
                return dict(result, status='hold_estimated_requires_independent_confirmation')
            if cycle >= self.config.max_steps:
                self._ended = True
                return dict(result, status='time_limit')
            from .policy import deterministic_action
            raw = deterministic_action(self.model, observation)
            if not np.isfinite(raw).all():
                raise ValueError('PPO 动作包含非有限值')
            action = np.clip(raw, -1.0, 1.0).astype(np.float32)
            request = self.interface.decode_action(action, sample.jaw_reference_m)
            # 这与仿真使用相同的平滑、滞后与工作空间数学。结果仍在 IK 和现场限界之前。
            _, candidate, limited = project_tcp_reference(
                sample.tcp_reference_base_m,
                sample.tcp_base_m,
                request.tcp_delta_m,
                smoothing=self.config.cartesian_smoothing,
                max_lag_m=self.config.max_reference_lag,
                workspace_low_m=self._workspace_low_m,
                workspace_high_m=self._workspace_high_m,
            )
            self._cycle = cycle + 1
            return dict(
                result,
                status='policy_request',
                raw_action=raw.tolist(),
                action=action.tolist(),
                tcp_delta_base_m=request.tcp_delta_m.tolist(),
                jaw_target_m=request.jaw_width_m,
                sim_envelope_ik_candidate_base_m=candidate.tolist(),
                sim_workspace_limited=limited,
            )
        except (ValueError, RuntimeError):
            self._ended = True
            raise


LIVE_CONTROL_PERIOD_MS = 100
LIVE_CYCLE_TOLERANCE_S = 0.020


def _execute_reach(reach, transport, sample, *, log):
    target = transport.pregrasp_target
    servo = transport.servo
    feedback = servo.feedback
    if log is not None:
        log.stage('ppo_reach', target_tcp_base_m=target.tolist(), max_policy_steps=reach.max_steps)
    while True:
        error = float(np.linalg.norm(target - sample.tcp_base_m))
        in_position = error <= HANDOFF_TOLERANCE_M
        if in_position and servo.is_settled(sample):
            return dict(
                cycle=feedback.cycle,
                target_tcp_base_m=target.tolist(),
                measured_tcp_base_m=sample.tcp_base_m.tolist(),
                error_m=error,
                gripper_width_m=sample.gripper_width_m,
            )
        if feedback.cycle >= reach.max_steps:
            raise HardwareTimeout(f'PPO Reach 未在时限内停稳到达预夹取位 · TCP 距目标 {error * 1000:.2f} mm')
        if in_position:
            # 既有阶段规则。进入 1 mm 交接容差后冻结动作，等待轨迹停稳。
            request = dict(
                raw_action=None,
                action=[0.0, 0.0, 0.0],
                tcp_delta_base_m=[0.0, 0.0, 0.0],
                tcp_candidate_base_m=sample.tcp_reference_base_m.tolist(),
                jaw_target_m=reach.config.initial_width,
                reason='reach_settling',
            )
        else:
            request = reach.request(sample, target)
        if log is not None:
            log.record('policy_request', cycle=feedback.cycle, scheduled_s=feedback.scheduled_s, **request)
        sample = servo.advance(
            cycle=feedback.cycle,
            scheduled_s=feedback.scheduled_s,
            tcp_candidate_base_m=request['tcp_candidate_base_m'],
            jaw_target_m=request['jaw_target_m'],
        )
        guard_cartesian_feedback(sample, transport.site.motion, check_speed=False)


def execute_ppo_grasp(policy, transport, limits, confirm, *, reach, log=None):
    """执行人工批准的一次有界回合。

    流程在观察位确认目标，等待 Reach 停稳后复拍，再将新反馈交给 Lift。
    每周期将策略的 Base 系米制请求交给伺服，异常时统一止停。
    """
    if not isinstance(limits, MotionLimits):
        raise MotionSafetyError('PPO 抓取需要现场运动限值')
    if not callable(confirm):
        raise MotionSafetyError('PPO 抓取需要人工确认')
    if not np.allclose(limits.T_flange_tcp, policy.calibration.T_flange_tcp, atol=1e-6, rtol=0):
        raise MotionSafetyError('现场 TCP 与策略保存的标定不一致')
    policy.reset()
    snapshot = transport.check_ready(limits)
    period = policy.control_period_s
    details = dict(
        snapshot,
        checkpoint_sha256=policy.checkpoint_sha256,
        control_period_s=period,
        max_policy_steps=policy.config.max_steps,
        max_policy_duration_s=period * policy.config.max_steps,
        workspace_min_m=list(limits.workspace_min_m),
        workspace_max_m=list(limits.workspace_max_m),
        max_tcp_speed_m_s=limits.max_linear_speed_m_s,
    )
    preview = transport.preview_reach()
    reach.check_target(np.asarray(preview['pregrasp_tcp_base_m']))
    if log is not None:
        log.stage('awaiting_ppo_confirmation', **preview)
    details.update(
        reach_checkpoint_sha256=reach.checkpoint_sha256,
        max_reach_duration_s=period * reach.max_steps,
        pregrasp_clearance_m=transport.site.geometry.pregrasp_clearance_m,
        **preview,
    )
    if confirm('ppo_grasp', details) is not True:
        raise MotionSafetyError('PPO 抓取回合未获人工确认')
    attempted = False
    try:
        _, sample, _ = transport.capture_confirmed_start(snapshot, reach_preview=preview)
        guard_cartesian_feedback(sample, limits, check_speed=False)
        attempted = True
        arrival = _execute_reach(reach, transport, sample, log=log)
        if log is not None:
            log.stage('pregrasp', **arrival)
        frame, sample, rotation = transport.capture_lift_start()
        guard_cartesian_feedback(sample, limits, check_speed=False)
        if log is not None:
            log.stage('ppo_lift', start_tcp_base_m=sample.tcp_base_m.tolist())
        decision = policy.start(
            frame, sample, tcp_rotation_base=rotation, pregrasp_tcp_base_m=transport.pregrasp_target
        )
        while decision['status'] == 'policy_request':
            if log is not None:
                log.record(
                    'policy_request',
                    cycle=decision['cycle'],
                    scheduled_s=decision['scheduled_s'],
                    raw_action=decision.get('raw_action'),
                    action=decision['action'],
                    tcp_delta_base_m=decision.get('tcp_delta_base_m'),
                    jaw_target_m=decision['jaw_target_m'],
                    tcp_candidate_base_m=decision['sim_envelope_ik_candidate_base_m'],
                    sim_workspace_limited=decision.get('sim_workspace_limited'),
                )
            sample = transport.servo.advance(
                cycle=decision['cycle'],
                scheduled_s=decision['scheduled_s'],
                tcp_candidate_base_m=decision['sim_envelope_ik_candidate_base_m'],
                jaw_target_m=decision['jaw_target_m'],
            )
            guard_cartesian_feedback(sample, limits, check_speed=False)
            decision = policy.step(sample)
    except BaseException as exc:
        if attempted:
            try:
                transport.servo.stop_and_hold('ppo_fault', fault=True)
            except Exception as stop_error:
                raise MotionSafetyError(f'PPO 故障 · {exc or type(exc).__name__} · {stop_error}') from exc
        if log is not None:
            log.record('control_rejected', error_type=type(exc).__name__, reason=str(exc))
        raise
    transport.servo.stop_and_hold(decision['status'])
    # 本体估计仅结束策略回合，实物成功由独立验收记录。
    return dict(decision, motion_sent=True, ppo_reach_arrival=arrival)


@dataclass(frozen=True)
class ForceGripWindow:
    """现场规则。仅 Lift 低位对中时将策略的闭合请求切换为持续力控。"""

    center_xy_base_m: np.ndarray
    span_m: float
    grasp_z_base_m: float
    xy_tolerance_m: float

    def __call__(self, tcp_base_m, width_m, requested_width_m):
        return (
            tcp_base_m[2] <= self.grasp_z_base_m + HANDOFF_TOLERANCE_M
            and np.linalg.norm(tcp_base_m[:2] - self.center_xy_base_m) <= self.xy_tolerance_m
            and self.span_m - 0.004 <= width_m <= self.span_m + 0.003
            and requested_width_m <= self.span_m
        )


class GraspSession:
    """组织固定观察位与低位复拍，向笛卡尔伺服提供各阶段的几何约束。"""

    def __init__(
        self, policy, site, arm, camera, gaps, *, warm_up, workspace_regions=None, planar_workspace=None, record=None
    ):
        self.policy, self.site, self.arm, self.camera = policy, site, arm, camera
        self.warm_up = warm_up
        self._regions = workspace_regions or (site.motion,)
        self._record = record
        self.pregrasp_target = None
        config = policy.config
        self.servo = RealManCartesianServo(
            arm,
            site.motion,
            site.gripper,
            site.geometry.speed_pct,
            gaps,
            WorkcellCollision(config),
            table_z_m=site.geometry.table_z_base_m,
            period_s=policy.control_period_s,
            tolerance_s=policy.cycle_tolerance_s,
            max_skipped_cycles=policy.max_skipped_cycles,
            reference_period_s=config.control_period,
            request_speed_m_s=config.tcp_request_speed_limit_m_s,
            joint_step_rad=config.joint_step,
            initial_width_m=config.initial_width,
            initial_gap_tolerance_m=START_GAP_TOLERANCE_M,
            jaw_margin_m=config.jaw_margin,
            jaw_step_m=config.jaw_delta_scale,
            workspace_regions=self._regions,
            planar_workspace=planar_workspace,
            record=record,
        )

    def _emit(self, event, **values):
        if self._record is not None:
            self._record(event, **values)

    def _require_observation_pose(self, tcp, rotation):
        policy = self.policy
        if np.linalg.norm(tcp - policy.start_tcp_base_m) > 0.001 or not np.allclose(
            rotation, policy.start_rotation_base, atol=0.005, rtol=0
        ):
            current_mm = np.round(1000 * tcp, 3).tolist()
            target_mm = np.round(1000 * policy.start_tcp_base_m, 3).tolist()
            raise MotionSafetyError(
                f'请先在示教器停到固定俯视观察位 · 当前 Base/Grip_plus TCP {current_mm} mm，'
                f'目标 {target_mm} mm，要求固定俯视腕姿'
            )

    def check_ready(self, limits):
        self.arm.require_motion_enabled()
        require_policy_camera(self.camera)
        frames = require_grip_plus(self.arm)
        actual = self.arm.read_state().T_base_flange @ limits.T_flange_tcp
        self._require_observation_pose(actual[:3, 3], actual[:3, :3])
        self._start = self.arm.motion_snapshot()
        self._require_observation_pose(self._start.tcp, self._start.rotation)
        limits_report = self.servo.preflight(self._start)
        self.warm_up(self.camera)
        return dict(
            controller=self.arm.identity,
            frames=frames,
            observation_tcp_base_m=self.policy.start_tcp_base_m.tolist(),
            **limits_report,
        )

    def preview_reach(self):
        """在请求人工批准前，用观察位实测方块中心检查整条任务的目标。"""
        try:
            _, _, report = self._capture_start(self._start, use_frame=False, capture_stage='before_confirmation')
        finally:
            self.servo.restore_receive_timeout()
        return dict(cube_center_base_m=report['final_cube_center_base_m'], **report['planned_targets'])

    def capture_confirmed_start(self, snapshot, *, reach_preview):
        require_grip_plus(self.arm)
        live = self.servo.verify_confirmed_start(snapshot['collision_stage'])
        sample, rotation, report = self._capture_start(live, use_frame=False, capture_stage='after_confirmation')
        center = np.asarray(report['final_cube_center_base_m'])
        shift = np.linalg.norm(center - reach_preview['cube_center_base_m'])
        limit = self.site.geometry.max_target_shift_m
        if shift > limit:
            raise MotionSafetyError(
                f'确认期间方块中心偏移 {shift * 1000:.2f} mm（限值 {limit * 1000:g} mm），' '请重新预检并确认'
            )
        self.pregrasp_target = np.asarray(reach_preview['pregrasp_tcp_base_m'])
        self.servo.hold_jaw_above(self.pregrasp_target[2])
        return None, sample, rotation

    def capture_lift_start(self):
        preview = self.servo.verify_handoff(self.pregrasp_target)
        self.policy.reset()
        sample, rotation, report = self._capture_start(
            preview, pregrasp=self.pregrasp_target, capture_stage='lift_handoff'
        )
        center = np.asarray(report['final_cube_center_base_m'])
        max_shift_m = self.site.geometry.max_target_shift_m
        shift = np.linalg.norm(center[:2] - self.pregrasp_target[:2])
        alignment = np.linalg.norm(center[:2] - sample.tcp_base_m[:2])
        self._emit(
            'pregrasp_vision_check',
            target_shift_m=float(shift),
            alignment_m=float(alignment),
            max_shift_m=max_shift_m,
        )
        if max(shift, alignment) > max_shift_m:
            raise MotionSafetyError('预夹取位复拍的方块中心偏移或夹指对中误差超出现场限值')
        self.lift_cube_center = center
        self.servo.enable_grasp(
            ForceGripWindow(center[:2], self._cube_span_m, self.site.geometry.grasp_tcp_z_base_m, max_shift_m)
        )
        return None, sample, rotation

    def _capture_start(self, live, *, capture_stage, pregrasp=None, use_frame=True):
        policy = self.policy
        estimate, tracker = capture_policy_target(
            policy.config, self.site, policy.calibration, self.arm, self.camera, tracker=policy.interface.tracker
        )
        observation = estimate.last_observation
        if observation is None or observation.tracking is None or observation.yaw_rad is None:
            raise MotionSafetyError('最后一帧缺少有效的实时检测或方块方向')
        if use_frame:
            policy.prepare_start_frame(observation.sample.to_frame(observation.T_base_color), reuse_detection=True)
        sample, rotation, tcp = self.servo.read_initial(live)
        report = assess_policy_target(
            policy, self.site, policy.calibration, tcp, estimate, tracker, pregrasp_tcp_base_m=pregrasp
        )
        if report['final_frame_accepted']:
            report['planned_targets'], workspace_rejections = assess_policy_waypoints(
                self.site, self._regions, report['final_cube_center_base_m'], lift_height_m=policy.config.lift_height
            )
            report['start_rejections'].extend(workspace_rejections)
        self._emit('vision_preflight', capture_stage=capture_stage, **report)
        if report['start_rejections']:
            center_mm = (np.asarray(report['final_cube_center_base_m']) * 1000).round(2).tolist()
            raise MotionSafetyError(
                'PPO 起始帧未通过 · ' + ' · '.join(report['start_rejections']) + f' · Base 方块中心 {center_mm} mm'
            )
        yaw = np.deg2rad(
            report['stationary_batch']['gripper_edge_error_deg_by_tcp_axis'][self.site.geometry.closing_axis_tcp]
        )
        self._cube_span_m = policy.calibration.cube_edge_m * (np.cos(yaw) + np.sin(yaw))
        return self.servo.start_clock(sample), rotation, report


def print_json(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def confirm_motion(action, details):
    """显示待执行的动作或连续轨迹参数，现场终端输入同名阶段后执行。"""
    if not sys.stdin.isatty():
        return False
    print_json({"request_confirmation": action, **details})
    token = action.upper()
    return input(f"现场确认区域安全并核对动作参数后输入 {token}，回车取消 > ").strip() == token


def warm_up_vision(camera):
    # 近桌时开流颜色收敛更慢。先丢弃约四秒的配对帧，再用原有门限定位。
    for _ in range(4 * camera.info["color_fps"]):
        camera.capture()


def run_ppo(args, calibration, data, log, *, profile):
    def confirm(action, details):
        log.record('confirmation_requested', action=action, details=details)
        accepted = confirm_motion(action, details)
        log.record('confirmation_answered', action=action, accepted=accepted)
        return accepted

    policy = RealPPOShadow(
        args.model,
        cycle_tolerance_s=LIVE_CYCLE_TOLERANCE_S,
        max_skipped_cycles=None,
        control_period_s=args.control_period_ms / 1000,
    )
    reach = RealPPOReach(args.reach_model, policy.start_tcp_base_m, policy.config)
    site = grasp_site(data, calibration)
    observation_site = grasp_site(read_site(profile.observation_site), calibration, until="pregrasp")
    validate_ppo_site(policy, observation_site, calibration)
    regions = (observation_site.motion, site.motion)
    site = combined_ppo_site(site, observation_site)
    planar_workspace = None
    if profile.planar_radius_m is not None:
        planar_workspace = PlanarWorkspace(tuple(policy.config.object_xy), profile.planar_radius_m)
        site = replace(site, motion=planar_workspace.enclose(site.motion))
        regions = (site.motion,)
    validate_ppo_site(policy, site, calibration)
    if site.geometry.grasp_tcp_z_base_m + policy.config.lift_height > site.motion.workspace_max_m[2]:
        raise ValueError("现场工作空间上界未覆盖策略抬升高度")
    gaps = load_gripper_calibration(profile.gripper_calibration)
    margin = policy.config.jaw_margin
    gaps.require_coverage(margin, JAW_WIDTH_SCALE_M - margin, require_commands=True)
    plan_startup = args.execute or args.plan_observation or args.prepare_site is not None
    workcell = None
    if plan_startup or args.validate_site:
        workcell = validate_observation_setup(
            policy, site, require_zero_path=args.validate_site and (args.from_zero or args.resume_zero)
        )
    prepare_motion = None
    if args.prepare_site is not None:
        prepare_motion = motion_limits(read_site(args.prepare_site), calibration)
        prepare_motion.require_in_workspace(policy.start_tcp_base_m, "准备阶段的目标观察位")
    summary = dict(
        command="ppo",
        profile=str(args.profile.resolve()),
        site=str(profile.grasp_site),
        observation_site=str(profile.observation_site),
        prepare_site=str(args.prepare_site) if args.prepare_site else None,
        gripper_calibration=str(profile.gripper_calibration),
        auto_prepare_observation=plan_startup,
        release_at_table=args.release_at_table,
        prepare_from_zero=args.from_zero,
        resume_from_zero_path=args.resume_zero,
        calibration=str(calibration.path),
        calibration_sha256=calibration.checksum(),
        checkpoint_sha256=policy.checkpoint_sha256,
        reach_checkpoint_sha256=reach.checkpoint_sha256,
        observation_tcp_base_m=policy.start_tcp_base_m.tolist(),
        pregrasp_tcp_z_base_m=site.geometry.grasp_tcp_z_base_m + site.geometry.pregrasp_clearance_m,
        planar_workspace_base_m=asdict(planar_workspace) if planar_workspace else None,
        control_period_s=policy.control_period_s,
        max_skipped_cycles=policy.max_skipped_cycles,
        approved_site_stage=data.get("max_grasp_stage", "lift"),
        scope=(
            "ppo_execution_requested"
            if args.execute
            else (
                "prepare_requested"
                if args.prepare_site is not None and not args.plan_observation and not args.validate_site
                else "read_only"
            )
        ),
        motion_enabled=(args.execute or args.prepare_site is not None)
        and not (args.validate_site or args.plan_observation),
    )
    print_json(summary)
    if args.validate_site:
        return 0
    log.stage('site_validated', **summary)
    config = policy.config
    log.stage('connect_controller', controller_ip=args.ip, motion_enabled=summary["motion_enabled"])
    with RealManArm(
        args.ip,
        port=args.port,
        timeout_ms=args.arm_timeout_ms,
        limits=site.motion,
        enable_motion=summary["motion_enabled"],
        confirm=confirm,
    ) as arm:
        if args.release_at_table:
            log.stage('release_at_table')
            released = release_ppo_jaw_at_table(policy, site, arm, gaps, workcell=workcell)
            log.record('jaw_released_at_table', gripper=asdict(released))
            print_json(dict(status='jaw_released_at_table', gripper=asdict(released)))
        if plan_startup:
            log.stage('traditional_route_preflight')
            route = plan_ppo_start(
                policy,
                site,
                arm,
                gaps,
                workcell=workcell,
                motion=prepare_motion,
                from_zero=args.from_zero,
                resume_zero=args.resume_zero,
            )
            log.stage('observation_route_planned', **route.report())
            print_json(dict(status='observation_route_planned', **route.report()))
            if args.plan_observation:
                log.finish('observation_route_planned', motion_sent=False)
                return 0
            action = (
                'prepare_zero' if args.from_zero else 'resume_zero' if args.resume_zero else 'prepare_observation'
            )
            log.stage('traditional_to_observation')
            prepared = prepare_ppo_start(policy, site, arm, gaps, route, action=action, record=log.record)
            log.stage('observation_pose', **prepared)
            print_json(prepared)
            if not args.execute:
                log.finish('ppo_start_prepared')
                return 0
        log.stage('observation_preflight')
        with RealSenseCamera(
            serial=calibration.camera_serial,
            width=config.vision_width,
            height=config.vision_height,
            fps=REALMAN_TABLETOP.camera_fps,
            timeout_ms=args.camera_timeout_ms,
        ) as camera:
            if args.execute:
                session = GraspSession(
                    policy,
                    site,
                    arm,
                    camera,
                    gaps,
                    warm_up=warm_up_vision,
                    workspace_regions=regions,
                    planar_workspace=planar_workspace,
                    record=log.record,
                )
                report = execute_ppo_grasp(policy, session, site.motion, confirm, reach=reach, log=log)
                report["motion_sent"] = session.servo.motion_sent
                report["feedback_slots_skipped"] = session.servo.feedback.skipped_cycles
                if report["status"] == "hold_estimated_requires_independent_confirmation":
                    log.stage('stopped_lift_audit')
                    try:
                        report["lift_audit"] = measure_stopped_lift(
                            policy, site, arm, session.servo.gripper, camera, session.lift_cube_center
                        )
                    except (RuntimeError, ValueError, OSError) as exc:
                        report["lift_audit"] = dict(status='lift_measurement_unavailable', detail=str(exc))
            else:
                gripper = RealManGripper(arm, limits=site.gripper)
                report = collect_ppo_preflight(
                    policy, site, calibration, arm, gripper, camera, warm_up=warm_up_vision
                )
                if report["final_frame_accepted"]:
                    targets, workspace_rejections = assess_policy_waypoints(
                        site, regions, report["final_cube_center_base_m"], lift_height_m=config.lift_height
                    )
                    report["planned_targets"] = targets
                    report["estimated_pregrasp_tcp_base_m"] = targets["pregrasp_tcp_base_m"]
                    report["start_rejections"].extend(workspace_rejections)
                    if not report["start_rejections"]:
                        try:
                            reach.check_target(np.asarray(targets["pregrasp_tcp_base_m"]))
                        except ValueError as exc:
                            report["start_rejections"].append(str(exc))
                report["measured_gripper_gap_command_mapping"] = True
    print_json(report)
    if args.execute:
        if report["status"] == "hold_estimated_requires_independent_confirmation" and report["motion_sent"]:
            log.stage('physical_confirmation', result=report)
            lift_height = config.lift_height
            minimum_mm = (lift_height - config.height_tolerance) * 1000
            prompt = (
                f"独立确认方块底面离台至少 {minimum_mm:g} mm 并稳定保持 {config.hold_seconds:g} 秒后"
                "输入 LIFT_CONFIRMED，回车结束 > "
            )
            if input(prompt).strip() == "LIFT_CONFIRMED":
                log.finish('physical_grasp_confirmed_by_operator', result=report, physical_success=True)
                print_json({"status": "physical_grasp_confirmed_by_operator", "physical_success": True})
                return 0
        log.finish(report["status"], result=report)
        return 2
    log.finish(report["status"], result=report)
    return 0 if not report["start_rejections"] else 2


def insertion_command(parser, argv, run, *, test=False):
    """测力与插入都默认只读，各自一次交互确认，禁止经过抓取或策略入口。"""
    parser.add_argument('--profile', type=Path, default=INSERTION_PROFILE)
    parser.add_argument('--run-dir', type=Path, default=REAL_DATA / ('force' if test else 'runs'))
    add_arm_arguments(parser, required=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-site', action='store_true', help='仅离线检查配置')
    mode.add_argument('--execute', action='store_true', help='启用现场交互确认后的持物运动')
    args = parser.parse_args(argv)
    if not args.validate_site and not args.ip:
        parser.error('只读或执行均需 --ip')
    if args.execute and not sys.stdin.isatty():
        parser.error('--execute 必须由现场交互终端启动')
    log = None
    trace = 'samples.jsonl' if test else 'trace.jsonl'
    try:
        site = InsertionSite(args.profile)
        missing = site.missing(test=test)
        report = None
        if not test and args.force_report:
            report = read_site(args.force_report)
            if not site.missing(test=True):
                force_settings(site, report)
                ToolForce(site, report)
        if not test and report is None:
            missing.append('--force-report')
        print_json(dict(period_ms=site.servo['period_ms'], missing_for_motion=missing, **site.turn_limits()))
        if args.validate_site:
            return 0
        if args.execute and missing:
            raise ValueError(f'执行前需补齐 {missing}')
        log = RunLog(args.run_dir)
        print_json(dict(summary=str(log.summary_path)))
        log.stage('configuration', profile=str(args.profile), execute=args.execute,
                  force_report=str(getattr(args, 'force_report', None)), parameters=read_site(args.profile))
        with RealManArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms, pose_stream=True,
                        limits=site.motion, enable_motion=args.execute, confirm=confirm_motion) as arm:
            frames = require_grip_plus(arm)
            software = arm.read_software()
            snapshot = arm.motion_snapshot()
            jaw = RealManGripper(arm).read_state()
            if report is not None:
                tested = next((s for s in report.get('stages', []) if s['stage'] == 'observation'), None)
                if (not tested or tested['frames'] != frames or tested['identity'] != arm.identity
                        or tested['collision_stage'] != snapshot.collision_stage):
                    raise MotionSafetyError('测力报告与当前机械臂、工具负载或碰撞防护等级不一致')
            status = dict(identity=arm.identity, software=software, frames=frames, jaw=asdict(jaw),
                          tcp_base_m=snapshot.tcp.tolist(), tool_base=snapshot.rotation.tolist(),
                          collision_stage=snapshot.collision_stage)
            log.stage('observation', **status)
            print_json(status)
            result = run(site, arm, snapshot, jaw, log, args, report)
        log.finish(trace_name=trace, **result)
        print_json(result)
        return 0 if result['status'] not in ('force_test_failed', 'operator_rejected', 'operator_aborted') else 1
    except (Exception, KeyboardInterrupt) as exc:
        phase = ''
        if log is not None:
            stage = log.summary['stages'][-1] if log.summary['stages'] else {}
            phase = stage.get('segment', stage.get('stage', ''))
            log.finish('failed', trace_name=trace, error=str(exc), error_type=type(exc).__name__)
        print(f'本次运行中止 · {phase} · {type(exc).__name__} · {exc}', file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


def insertion_path(site, guard, start):
    """仅在足够净空处旋转与平移，再垂直下降；预检位姿与执行共用。"""
    snap, frame, g = guard.snapshot, guard.frame, site.geometry
    final, down = frame.to_base(start, np.array(DOWN))
    height = max(snap.tcp[2], final[2] + 0.005)
    raised = np.r_[snap.tcp[:2], height]
    targets = [(raised, down), (np.r_[final[:2], height], down), (final, down)]
    if height > snap.tcp[2]:
        targets.insert(0, (raised, snap.rotation))
    q = guard.preview(targets)
    tip = start + np.array(DOWN) @ g.tip_tcp
    bottom = tip.copy()
    bottom[2] = BOTTOM_TARGET
    # 窄缝须先推开才有下降路径。仅预检居中终点时按刚好容纳插入块的开口放置侧块。
    # 入口、倾斜和实际每一步都使用当时估计，不能把预检中的假设当作推拨结果。
    estimate = guard.estimate
    shift = max(0., g.peg[0] - estimate.initial_gap) / 2
    if shift:
        opened = estimate.centers + np.array([[-shift, 0., 0.], [shift, 0., 0.]])
        if shift > site.servo['max_push_m']:
            raise MotionSafetyError('居中试插所需的侧块位移超过推拨行程')
        guard.update(guard.width, preview_centers=opened)
    try:
        guard.preview([frame.to_base(bottom - np.array(DOWN) @ g.tip_tcp, np.array(DOWN))], contact=True, start=q)
    finally:
        if shift:
            guard.update(guard.width)
    # 只预检倾斜和卸载的可达性，实际方向由接触状态机选择。
    for sign in (-1, 1):
        turn = rotation_matrix([0., sign * np.deg2rad(6), 0.]) @ DOWN
        edge = tip + [sign * min(0.003, site.servo['max_push_m']), 0., 0.]
        guard.preview([frame.to_base(edge - turn @ g.tip_tcp, turn)], contact=True, start=q)
    return targets


def estimated_insertion(s, still, settings):
    """底面最高点确定深度，最低点用于防撞。TCP 只能估计工件状态。"""
    g = s.geometry
    depth = g.height - s.highest
    relative = (s.centers - s.tip) @ s.rotation
    minimum = g.edge / 2 + g.peg[0] / 4
    between = relative[0, 0] < -minimum and relative[1, 0] > minimum
    aligned = (abs(relative[:, 1]) < g.peg[1] / 4).all() and abs(s.axis @ s.rotation[:, 0]) >= np.cos(np.deg2rad(5))
    axial, lateral = abs(s.wrench[2]), np.linalg.norm(s.wrench[:2])
    if s.lowest <= BOTTOM_TARGET:
        # 接近桌面时允许轻微轴向承载，侧向卡滞不能算触底。
        quiet = axial < settings.relief_n and lateral < settings.lateral_n
    else:
        quiet = axial < settings.edge_n and lateral < settings.stuck_n
    passed = (still and between and aligned and quiet and s.rotation[2, 2] >= np.cos(np.deg2rad(5))
              and s.highest <= BOTTOM_BAND and s.lowest >= -1e-9)
    return float(depth), bool(passed)


def check_side_limits(s, initial, servo, guide, *, log=None, timestamp=None):
    """活动区域只作参考，每块相对初始位置的行程仍按最大可能外移复核。"""
    centers = s.possible_centers(guide)
    margin = float(boundary_margin(centers, s.rotations, s.geometry))
    travel = np.linalg.norm(centers - initial, axis=1)
    if travel.max() > servo['max_push_m']:
        reason = f"侧块超过推拨行程 · {travel.max()*1000:.3f}/{servo['max_push_m']*1000:g} mm"
        if log is not None:
            log.record('side_limit_trip', error=reason, state_timestamp_s=timestamp,
                       initial_task_m=initial.tolist(), centers_task_m=s.centers.tolist(),
                       possible_centers_task_m=centers.tolist(), max_push_m=servo['max_push_m'],
                       estimated_travel_m=np.linalg.norm(s.centers - initial, axis=1).tolist(),
                       possible_travel_m=travel.tolist(), margin_m=margin,
                       estimated_margin_m=float(boundary_margin(s.centers, s.rotations, s.geometry)),
                       depth_mm=float((s.geometry.height - s.highest)*1000), gap_m=float(s.gap),
                       tip_task_m=s.tip.tolist(), push_force_n=s.push_force,
                       **(guide.status() if guide else {}))
        raise MotionSafetyError(reason)
    return margin


def pause_insertion(stream, reason, *, target=None, guide=None):
    """只有明确的任务等待超时进入此处。终端等待期间保持同一线程的安全回读。"""
    read_only = stream.stop_requested
    stopped = stream.pause(reason)
    sample = stream.read_paused(stopped)
    frame, estimate = stream.guard.frame, stream.guard.estimate
    tcp, tool = frame.to_task(sample.tcp, sample.rotation)
    s = Sensors(tcp, tool, tcp, sample.width, stream.force.for_guide(),
                estimate.centers, estimate.rotations, stream.site.geometry)
    margin = check_side_limits(s, estimate.initial, stream.site.servo, guide,
                               log=stream.log, timestamp=sample.state.timestamp_s)
    state = dict(reason=reason, read_only=read_only, tcp_task_m=tcp.tolist(),
                 gap_mm=float(s.gap * 1000), margin_mm=margin * 1000,
                 clearance_mm=float(s.lowest * 1000), depth_mm=float((s.geometry.height - s.highest) * 1000),
                 lateral_n=s.push_force, axial_n=float(s.wrench[2]), jaw=asdict(sample.jaw))
    if guide is not None:
        state.update(direction=int(guide.direction), push=bool(guide.push), retract=bool(guide.retract))
    stream.log.record('paused', **state)
    action = '延长只读验收' if read_only else '复核并继续当前动作'
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)  # 忽略停稳前已键入的确认
    mode = '接近'
    if guide is not None:
        mode = '抬升' if guide.retract else '推拨' if guide.push else '插入'
        mode = '近桌验收' if read_only else f'{mode} · 当前方向{"右" if guide.direction > 0 else "左"}'
    print(f'\n已确认停稳 · {reason}\n{mode} · 深度 {state["depth_mm"]:.2f} mm\n'
          f'间隙 {s.gap*1000:.2f} mm · 边界余量 {margin*1000:.2f} mm · 最低净空 {s.lowest*1000:.2f} mm\n'
          f'横向 {s.push_force:.3f} N · 轴向 {s.wrench[2]:.3f} N · '
          f'夹爪 {sample.jaw.opening_raw} / {sample.jaw.force_g} g\n'
          f'确认工位和装夹未变后输入 C {action}，Q 或回车终止 > ', end='', flush=True)
    while sys.stdin.isatty():
        if select.select([sys.stdin], [], [], 0)[0]:
            if sys.stdin.readline().strip().upper() != 'C':
                break
            stream.resume(stopped, target=target, read_only=read_only)
            stream.log.record('resumed', read_only=read_only)
            return True
        stream.read_paused(stopped)
    stream.log.record('operator_aborted', reason=reason)
    return False


def insert_held(stream, settings):
    site, guard = stream.site, stream.guard
    frame, estimate = guard.frame, guard.estimate
    guide = before = held_since = stopped_at = None
    settling_push = False
    return_height = None
    sustained_contact = False
    start = progress = monotonic()
    deadline = start + site.motion.completion_timeout_s
    best_depth = best_gap = -np.inf
    stream.contact = True
    while True:
        sample = stream.read(guide=guide)
        now = sample.state.timestamp_s
        tcp, tool = frame.to_task(sample.tcp, sample.rotation)
        reference, reference_tool = frame.to_task(stream.reference, stream.orientation)
        s = Sensors(tcp, tool, reference, sample.width, stream.force.for_guide(),
                    estimate.centers.copy(), estimate.rotations.copy(), site.geometry, reference_tool)
        if guide is None:
            guide = ContactGuide.start(s, settings)
        elif before is not None and stopped_at is None and stream.fresh:
            motion = estimate.propagate(before, s, guide)
            s = replace(s, centers=estimate.centers.copy(), push_delta=motion)
            guard.update(sample.width)
        margin = check_side_limits(s, estimate.initial, site.servo, guide, log=stream.log, timestamp=now)
        depth, passed = estimated_insertion(s, sample.still, settings)
        if s.lowest < -1e-9:
            raise MotionSafetyError('实测持物底角低于桌面')
        contact = s.lowest <= BOTTOM_TARGET and abs(s.wrench[2]) >= settings.onset_n
        if stopped_at is None and (s.lowest <= guard.command_clearance or contact):
            # 低跟随仍可能有待执行的下行量。先请求停止轨迹，再仅按实测反馈验收。
            stream.request_stop()
            stopped_at = now
            passed = False  # 本帧采于止停请求之前
            stream.log.record('bottom_stop', clearance_mm=float(s.lowest * 1000),
                              axial_n=float(abs(s.wrench[2])))
        if not stream.fresh:
            # 迟到帧仍检查可能外移及近桌保护，但不能拼入连续轻载或成功窗口。
            guide.push_window.clear()
            held_since = None
            before = s
            continue
        if depth > best_depth + 0.0002 or s.gap > best_gap + 0.0002:
            best_depth, best_gap = max(depth, best_depth), max(s.gap, best_gap)
            progress = now
        if passed:
            if held_since is None:
                held_since = now
                sustained_contact = contact
            else:
                sustained_contact &= contact
        else:
            held_since = None
        held = 0. if held_since is None else now - held_since
        # 力矩参考点与控制输入一致，换表达轴时不叠加 Task 原点至 TCP 的力臂。
        stream.log.record('insertion', state_timestamp_s=now, depth_mm=depth * 1000, hold_s=held, gap_m=float(s.gap),
                          push_force_n=s.push_force, push_mean_n=guide.push_mean_n, push_delta_mm=s.push_delta * 1000,
                          contact_travel_mm=float((s.contact_travel(guide.direction) + s.push_delta) * 1000),
                          no_progress_s=now - progress,
                          clearance_mm=float(s.lowest * 1000), bottom_contact=bool(contact),
                          margin_m=margin, tip_task_m=s.tip.tolist(), tcp_task_m=tcp.tolist(),
                          tool_task=tool.tolist(), centers_task_m=s.centers.tolist(), yaw_rad=s.yaw.tolist(),
                          wrench_tcp=s.wrench.tolist(), wrench_base=transform_wrench(s.wrench, sample.rotation).tolist(),
                          wrench_task=transform_wrench(s.wrench, tool).tolist(),
                          confidence=estimate.confidence.tolist(), **guide.status())
        if held >= 0.5:
            return dict(estimated_success=True, duration_s=monotonic() - start,
                        completion='bottom_contact' if sustained_contact else 'near_bottom',
                        clearance_mm=float(s.lowest * 1000), depth_mm=depth * 1000,
                        margin_mm=margin * 1000, hold_s=held)
        reason = None
        if stopped_at is not None:
            if now - stopped_at > 2.:
                reason = '近桌止停后 2 秒未满足稳定插入条件'
        elif now >= deadline:
            reason = f'插入任务达到 {site.motion.completion_timeout_s:g} 秒时限'
        elif now - progress >= 20.:
            reason = '连续 20 秒插入深度与开口均无进展'
        if reason:
            paused = monotonic()
            if not pause_insertion(stream, reason, guide=guide):
                return dict(status='operator_aborted', reason=reason)
            progress = monotonic()
            start += progress - paused
            deadline = progress + site.motion.completion_timeout_s if now >= deadline else deadline + progress - paused
            if stopped_at is not None:
                stopped_at = progress
            before = held_since = None
            guide.push_window.clear()
            guide.push_mean_n = None
            continue
        if stopped_at is not None:
            before = s
            continue
        pushing = guide.push and not guide.retract
        base = guide.update(s, guide.margins(s))
        if pushing and (guide.opened or guide.retract):
            # 同一次推拨只定一次底面中心目标，换向已有的抬离也计入。倾斜时为最低角留 2 mm。
            return_height = s.geometry.height + max(.003, s.tip[2] - s.lowest + .002)
            settling_push = True
        elif (settling_push and s.tip[2] >= return_height - .00035
              and sample.still and np.linalg.norm(reference - tcp) < .00035
              and np.linalg.norm(rotation_vector(reference_tool, tool)) < .002):
            settling_push = False
        if settling_push:
            # 保持横向和倾角，按参考高度扣除尚未走完的上行量，保留力控退让。
            stream.step.fill(0.)  # 上一拍的退让量也不能带入下一拍
            stream.log.record('push_settling', state_timestamp_s=now, still=bool(sample.still),
                              return_height_m=float(return_height),
                              lag_m=float(np.linalg.norm(reference - tcp)),
                              angle_rad=float(np.linalg.norm(rotation_vector(reference_tool, tool))))
            base[:2] = base[3:] = 0.
            remaining = return_height - (reference[2] + s.command_offset[2])
            base[2] = max(0., base[2], min(remaining, settings.axial_step_m))
        elif return_height is not None:
            # 试插要回正对中。换向则等新推拨侧的底边转到下方，再交回原引导。
            if guide.opened:
                center = s.center[:2] + guide.trim * s.axis[:2]
                aligned = s.rotation[2, 2] >= np.cos(.002) and np.linalg.norm(center - s.tip[:2]) < .0004
            else:
                aligned = guide.direction * s.rotation[2, 0] <= 0.
            if aligned:
                return_height = None
            else:
                base[2] = max(0., base[2])
        dp, dr = combine(base, np.zeros(6), s.command_offset)
        stream.send(frame.axes @ dp, frame.axes @ dr)
        before = s


def run_insertion(site, arm, snapshot, jaw, log, args, report):
    width = site.jaw_width(jaw)
    with RealSenseCamera(serial=site.calibration.camera_serial, timeout_ms=args.camera_timeout_ms,
                         depth_width=site.vision.get('depth_width')) as camera:
        warm_up_vision(camera)
        try:
            frame, estimate, start, vision = observe_insertion(site, camera, arm, snapshot, log=log)
        except UnstableObservation as error:
            if not args.execute or not sys.stdin.isatty() or input(
                    f'{error}\n输入 R 在原位重新观测一次，回车终止 > ').strip().upper() != 'R':
                raise
            arm.require_same_start(snapshot, arm.motion_snapshot())
            site.jaw_width(RealManGripper(arm).read_state(), jaw.opening_raw, jaw.force_g)
            log.stage('observation_retry', reason=str(error))
            for name in ('observation.npz', 'observation.png', 'hsv.png'):
                (log.directory / name).rename(log.directory / ('first_' + name))
            frame, estimate, start, vision = observe_insertion(site, camera, arm, snapshot, log=log)
    log.stage('localization', evaluation_version=INSERTION_VERSION, **vision)
    print_json(vision)
    if vision['margin_m'] < site.servo['boundary_reserve_m']:
        print(f"侧块初始边界余量 {vision['margin_m']*1000:.2f} mm，低于建议值。请核对区域外净空。")
    guard = InsertionGuard(site, snapshot, width, frame=frame, estimate=estimate)
    targets = insertion_path(site, guard, start)
    preview = dict(**vision, path=[dict(tcp_m=p.tolist(), rotation=r.tolist()) for p,r in targets],
                   **site.turn_limits(),
                   table_z_base_m=site.table, tip_tcp_m=list(site.geometry.tip_tcp),
                   upright_contact_tcp_z_base_m=site.table + site.geometry.tip_tcp[2],
                   min_command_clearance_m=guard.command_clearance,
                   max_force_n=site.force['max_force_n'], max_torque_nm=site.force['max_torque_nm'])
    log.stage('insertion_preflight', **preview)
    if not args.execute and (report is None or site.missing()):
        return dict(status='read_only', **preview)
    settings = force_settings(site, report)
    preview = dict(**preview, settings=asdict(settings), compensate_pitch=report['compensate_pitch'],
                   approach_cruise_m_s=site.servo['approach_cruise_m_s'], contact_cruise_m_s=site.servo['contact_cruise_m_s'],
                   approach_lead_m=site.servo['approach_lead_m'], contact_speed_m_s=site.servo['contact_speed_m_s'],
                   contact_sign=site.force['contact_sign'], measurement_origin_tcp_m=site.force['measurement_origin_tcp_m'])
    # 两种入口共用同一次只读测零。人工确认期间不沿用旧采样时钟或旧反馈。
    with PoseStream(arm, guard, jaw, log) as check:
        check.force = ToolForce(site, report)
        values = check.baseline()
        preview.update(median_tool=check.force.bias.tolist(),
                       axial_p99_n=float(np.percentile(abs(values[:, 2] - check.force.bias[2]), 99)))
    if not args.execute:
        return dict(status='read_only', **preview)
    print('自动预检通过 · 请核对当前工位、路径净空和装夹', flush=True)
    with PoseStream(arm, guard, jaw, log) as stream:
        stream.force = check.force
        stream.confirm('insert_held', preview)
        log.stage('approach')
        for label, target in zip(('抬高', '转向', '平移', '下降')[-len(targets):], targets):
            log.stage('approach', segment=label, tcp_m=target[0].tolist())
            print(f'接近 · {label} · {1000*np.linalg.norm(target[0] - stream.reference):.1f} mm', flush=True)
            while True:
                try:
                    stream.move(target)
                    break
                except TravelTimeout as error:
                    reason = f'接近 · {label} · {error}'
                    if not pause_insertion(stream, reason, target=target):
                        return dict(status='operator_aborted', reason=reason)
        log.stage('entry_tare')
        print('预插入位已停稳，重新测零后开始柔顺插入', flush=True)
        stream.baseline(entry=True)
        settings = replace(settings, light_push_n=max(settings.light_push_n, stream.force.entry_lateral_p99))
        reference = 'sdk' if site.force['measurement_origin_tcp_m'] is None else 'peg_tip'
        log.stage('insertion', settings=asdict(settings), wrench_reference=reference)
        result = insert_held(stream, settings)
    if result.get('status') == 'operator_aborted':
        return result
    log.stage('estimated_success', **result)
    print_json(result)
    print('已停稳并保持夹持。' + ('近桌区检测到持续轴向接触，请人工确认触底。'
                             if result['completion'] == 'bottom_contact' else '已达到插入深度，未确认触底。'))
    answers = {}
    for key, label in [('inserted', '实际插入成功'), ('slip', '发生滑移'), ('out_of_bounds', '侧块越界')]:
        reply = input(f'{label}？[y/n，回车暂不确认] ').strip().lower()
        answers[key] = {'y': True, 'n': False}.get(reply)
    if answers['inserted'] is False or answers['slip']:
        status = 'operator_rejected'
    else:
        status = 'operator_confirmed' if answers['inserted'] and answers['slip'] is False else 'estimated_success'
    return dict(status=status, **result, operator=answers)
