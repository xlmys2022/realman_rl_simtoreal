"""组织观察位定位、PPO Reach、预夹取复拍和 PPO Lift 的现场交接。"""

from dataclasses import dataclass

import numpy as np

from ..hardware import HardwareTimeout
from ..hardware.cartesian_servo import HANDOFF_TOLERANCE_M, RealManCartesianServo, guard_cartesian_feedback
from ..hardware.realman import require_grip_plus
from ..hardware.safety import MotionLimits, MotionSafetyError
from ..hardware.workcell import WorkcellCollision
from .ppo_preflight import assess_policy_target, assess_policy_waypoints, capture_policy_target, require_policy_camera
from .ppo_startup import START_GAP_TOLERANCE_M


LIVE_CONTROL_PERIOD_MS = 100
LIVE_CYCLE_TOLERANCE_S = .020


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
            return dict(cycle=feedback.cycle, target_tcp_base_m=target.tolist(),
                        measured_tcp_base_m=sample.tcp_base_m.tolist(), error_m=error,
                        gripper_width_m=sample.gripper_width_m)
        if feedback.cycle >= reach.max_steps:
            raise HardwareTimeout(f'PPO Reach 未在时限内停稳到达预夹取位 · TCP 距目标 {error * 1000:.2f} mm')
        if in_position:
            # 既有阶段规则。进入 1 mm 交接容差后冻结动作，等待轨迹停稳。
            request = dict(raw_action=None, action=[0., 0., 0.], tcp_delta_base_m=[0., 0., 0.],
                           tcp_candidate_base_m=sample.tcp_reference_base_m.tolist(),
                           jaw_target_m=reach.config.initial_width, reason='reach_settling')
        else:
            request = reach.request(sample, target)
        if log is not None:
            log.record('policy_request', cycle=feedback.cycle, scheduled_s=feedback.scheduled_s, **request)
        sample = servo.advance(cycle=feedback.cycle, scheduled_s=feedback.scheduled_s,
                               tcp_candidate_base_m=request['tcp_candidate_base_m'], jaw_target_m=request['jaw_target_m'])
        guard_cartesian_feedback(sample, transport.site.motion, check_speed=False)


def execute_ppo_grasp(policy, transport, limits, confirm, *, reach=None, log=None):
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
            guard_cartesian_feedback(sample, limits)
            decision = policy.start(frame, sample, tcp_rotation_base=rotation)
        else:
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
            decision = policy.start(frame, sample, tcp_rotation_base=rotation,
                                    pregrasp_tcp_base_m=transport.pregrasp_target)
        while decision['status'] == 'policy_request':
            if log is not None:
                log.record('policy_request', cycle=decision['cycle'], scheduled_s=decision['scheduled_s'],
                           raw_action=decision.get('raw_action'), action=decision['action'],
                           tcp_delta_base_m=decision.get('tcp_delta_base_m'), jaw_target_m=decision['jaw_target_m'],
                           tcp_candidate_base_m=decision['sim_envelope_ik_candidate_base_m'],
                           sim_workspace_limited=decision.get('sim_workspace_limited'))
            if reach is None:
                limits.require_segment(sample.tcp_reference_base_m, decision['sim_envelope_ik_candidate_base_m'])
            # 下发异常也可能已经运动。进入该调用前就记录需要止停。
            attempted = True
            sample = transport.servo.advance(
                cycle=decision['cycle'], scheduled_s=decision['scheduled_s'],
                tcp_candidate_base_m=decision['sim_envelope_ik_candidate_base_m'],
                jaw_target_m=decision['jaw_target_m'])
            guard_cartesian_feedback(sample, limits, check_speed=reach is None)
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
    if attempted:
        transport.servo.stop_and_hold(decision['status'])
    # 本体估计仅结束策略回合，实物成功由独立验收记录。
    result = {**decision, 'motion_sent': attempted}
    if arrival is not None:
        result['ppo_reach_arrival'] = arrival
    return result


@dataclass(frozen=True)
class ForceGripWindow:
    """现场规则。仅 Lift 低位对中时将策略的闭合请求切换为持续力控。"""

    center_xy_base_m: np.ndarray
    span_m: float
    grasp_z_base_m: float
    xy_tolerance_m: float

    def __call__(self, tcp_base_m, width_m, requested_width_m):
        return (tcp_base_m[2] <= self.grasp_z_base_m + HANDOFF_TOLERANCE_M
                and np.linalg.norm(tcp_base_m[:2] - self.center_xy_base_m) <= self.xy_tolerance_m
                and self.span_m - .004 <= width_m <= self.span_m + .003
                and requested_width_m <= self.span_m)


class GraspSession:
    """组织固定观察位与低位复拍，向笛卡尔伺服提供各阶段的几何约束。"""

    def __init__(self, policy, site, arm, camera, gaps, *, warm_up, workspace_regions=None,
                 planar_workspace=None, record=None, monitor=None):
        self.policy, self.site, self.arm, self.camera = policy, site, arm, camera
        self.warm_up = warm_up
        self._regions = workspace_regions or (site.motion,)
        self._record = record
        self.pregrasp_target = None
        config = policy.config
        self.servo = RealManCartesianServo(
            arm, site.motion, site.gripper, site.geometry.speed_pct, gaps, WorkcellCollision(config),
            table_z_m=site.geometry.table_z_base_m, period_s=policy.control_period_s, tolerance_s=policy.cycle_tolerance_s,
            max_skipped_cycles=policy.max_skipped_cycles, reference_period_s=config.control_period,
            request_speed_m_s=config.tcp_request_speed_limit_m_s, joint_step_rad=config.joint_step,
            initial_width_m=config.initial_width, initial_gap_tolerance_m=START_GAP_TOLERANCE_M,
            jaw_margin_m=config.jaw_margin, jaw_step_m=config.jaw_delta_scale,
            workspace_regions=self._regions, planar_workspace=planar_workspace, record=record, monitor=monitor,
        )

    def _emit(self, event, **values):
        if self._record is not None:
            self._record(event, **values)

    def _require_observation_pose(self, tcp, rotation):
        policy = self.policy
        if (np.linalg.norm(tcp - policy.start_tcp_base_m) > .001
                or not np.allclose(rotation, policy.start_rotation_base, atol=.005, rtol=0)):
            current_mm = np.round(1000 * tcp, 3).tolist()
            target_mm = np.round(1000 * policy.start_tcp_base_m, 3).tolist()
            raise MotionSafetyError(f'请先在示教器停到固定俯视观察位 · 当前 Base/Grip_plus TCP {current_mm} mm，'
                                    f'目标 {target_mm} mm，要求固定俯视腕姿')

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
        return dict(controller=self.arm.identity, frames=frames,
                    observation_tcp_base_m=self.policy.start_tcp_base_m.tolist(), **limits_report)

    def preview_reach(self):
        """在请求人工批准前，用观察位实测方块中心检查整条任务的目标。"""
        try:
            _, _, report = self._capture_start(self._start, use_frame=False, capture_stage='before_confirmation')
        finally:
            self.servo.restore_receive_timeout()
        return dict(cube_center_base_m=report['final_cube_center_base_m'], **report['planned_targets'])

    def capture_confirmed_start(self, snapshot, *, reach_preview=None):
        require_grip_plus(self.arm)
        live = self.servo.verify_confirmed_start(snapshot['collision_stage'])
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
            self.servo.hold_jaw_above(self.pregrasp_target[2])
        return None, sample, rotation

    def capture_lift_start(self):
        preview = self.servo.verify_handoff(self.pregrasp_target)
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
        self.servo.enable_grasp(
            ForceGripWindow(center[:2], self._cube_span_m, self.site.geometry.grasp_tcp_z_base_m, max_shift_m)
        )
        return None, sample, rotation

    def _capture_start(self, live, *, capture_stage, pregrasp=None, use_frame=True):
        policy = self.policy
        estimate, tracker = capture_policy_target(policy.config, self.site, policy.calibration, self.arm, self.camera,
                                                  tracker=policy.interface.tracker)
        observation = estimate.last_observation
        if observation is None or observation.tracking is None or observation.yaw_rad is None:
            raise MotionSafetyError('最后一帧缺少有效的实时检测或方块方向')
        if use_frame:
            policy.prepare_start_frame(observation.sample.to_frame(observation.T_base_color), reuse_detection=True)
        sample, rotation, tcp = self.servo.read_initial(live)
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
        return self.servo.start_clock(sample), rotation, report
