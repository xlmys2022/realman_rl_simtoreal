"""现场参数、观测复核、传统启动路径及夹爪准备。"""

import json
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Callable

import numpy as np

from . import CONFIGS, REALMAN_TABLETOP
from .control import GripperState, find_observation_route, joint_edge_samples, observation_solution
from .hardware import HardwareError
from .hardware.arm import MotionSnapshot, require_grip_plus
from .hardware.gripper import JAW_IDLE_MODES, RealManGripper
from .hardware.safety import GripperLimits, GripperOpeningLimits, MotionLimits, MotionSafetyError, WorkcellCollision
from .lift import make_visual_tracker
from .vision import CalibrationError, RealCubeLocalizer

GRASP_STAGES = ("open", "align", "pregrasp", "descend", "close", "lift")
DEFAULT_PROFILE = CONFIGS / "realman.json"
MAX_APPROVED_PLANAR_RADIUS_M = 0.020


@dataclass(frozen=True)
class DeploymentProfile:
    """同一工位的外参、夹距和两段现场限值。文件路径相对于清单。"""

    calibration: Path
    gripper_calibration: Path
    observation_site: Path
    grasp_site: Path
    planar_radius_m: float | None


def read_deployment_profile(path=DEFAULT_PROFILE):
    path = Path(path).expanduser().resolve()
    data = read_site(path)
    fields = ('calibration', 'gripper_calibration', 'observation_site', 'grasp_site')
    for name in fields:
        if not isinstance(data.get(name), str) or not data[name].strip():
            raise ValueError(f'{path} 需要 {name} 文件路径')
    radius = data.get('planar_radius_m')
    if radius is not None and (
        type(radius) not in (int, float) or not 0.00015 < radius <= MAX_APPROVED_PLANAR_RADIUS_M
    ):
        raise ValueError(f'{path} 的平面验收半径须大于安全边距且不超过 20 mm')
    return DeploymentProfile(*(path.parent / data[name] for name in fields), planar_radius_m=radius)


@dataclass(frozen=True)
class GraspGeometry:
    table_z_base_m: float
    grasp_tcp_z_base_m: float
    jaw_open_gap_m: float
    pregrasp_clearance_m: float
    lift_height_m: float
    closing_axis_tcp: str
    max_tool_tilt_deg: float
    max_jaw_yaw_error_deg: float
    max_visual_z_error_m: float
    max_target_shift_m: float
    speed_pct: int

    def __post_init__(self):
        for name, value in vars(self).items():
            if name != "closing_axis_tcp" and (type(value) not in (int, float) or not isfinite(value)):
                raise ValueError(f"grasp.{name} 需要现场确认的有限数值")
        if self.grasp_tcp_z_base_m <= self.table_z_base_m:
            raise ValueError("经实物验收的夹持 TCP Z 必须高于桌面")
        if min(self.jaw_open_gap_m, self.lift_height_m, self.max_visual_z_error_m, self.max_target_shift_m) <= 0:
            raise ValueError("抓取开口、距离和视觉容差需要正值")
        if self.pregrasp_clearance_m <= 0.001:
            raise ValueError("预抓取高度差须超过 1 mm 的 TCP 到位容差")
        if self.closing_axis_tcp not in ("x", "y"):
            raise ValueError("closing_axis_tcp 须填写实测的 TCP x 或 y 夹紧轴")
        if not (0 < self.max_tool_tilt_deg <= 5 and 0 < self.max_jaw_yaw_error_deg <= 15):
            raise ValueError("固定俯视流程要求工具倾角容差至多 5°、夹指对边容差至多 15°")
        if type(self.speed_pct) is not int or self.speed_pct <= 0:
            raise ValueError("grasp.speed_pct 必须为正整数")


@dataclass(frozen=True)
class GraspSite:
    motion: MotionLimits
    gripper: GripperLimits | GripperOpeningLimits
    geometry: GraspGeometry


def read_site(path):
    """只读取配置。允许按验收进度逐节填写，未用到的节无需填值。"""
    path = Path(path).expanduser()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取现场抓取配置 {path} · {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("现场抓取配置必须为 JSON 对象")
    return data


def _section(data, name, cls, *, fields=None, **extra):
    values = data.get(name)
    if not isinstance(values, dict):
        raise ValueError(f"现场抓取配置缺少 {name} 节")
    if fields is not None:
        values = {field: values.get(field) for field in fields}
    missing = [key for key, value in values.items() if value is None]
    if missing:
        raise ValueError(f"现场参数未填写 · {', '.join(f'{name}.{key}' for key in missing)}")
    try:
        return cls(**values, **extra)
    except TypeError as exc:
        raise ValueError(f"{name} 节的字段不完整或重复 · {exc}") from exc


def motion_limits(data, calibration):
    return _section(data, "motion", MotionLimits, T_flange_tcp=calibration.T_flange_tcp)


def gripper_limits(data):
    return _section(data, "gripper", GripperLimits)


def gripper_opening_limits(data):
    return _section(
        data, "gripper", GripperOpeningLimits, fields=("open_speed_raw", "open_feedback_raw", "completion_timeout_s")
    )


def grasp_site(data, calibration, *, until="lift"):
    if calibration.camera_parent != "tcp" or not calibration.camera_serial:
        raise ValueError("固定俯视流程需要含相机序列号的 Grip_plus TCP 手眼标定")
    if until not in GRASP_STAGES:
        raise ValueError("无效抓取阶段")
    allowed_stage = data.get("max_grasp_stage", "lift")
    if allowed_stage not in GRASP_STAGES:
        raise ValueError("现场 max_grasp_stage 无效")
    if GRASP_STAGES.index(until) > GRASP_STAGES.index(allowed_stage):
        raise ValueError(f"当前现场配置只批准执行到 {allowed_stage}")
    motion = motion_limits(data, calibration)
    gripper = gripper_limits(data) if until in ("close", "lift") else gripper_opening_limits(data)
    geometry = _section(data, "grasp", GraspGeometry)
    if (
        geometry.jaw_open_gap_m <= calibration.cube_edge_m
        or max(geometry.max_visual_z_error_m, geometry.max_target_shift_m) > calibration.cube_edge_m / 2
    ):
        raise ValueError("夹指净开口须大于方块边长，视觉误差上限须在半边长内")
    if geometry.lift_height_m - geometry.max_target_shift_m <= 0.001:
        raise ValueError("最小可判定抬升高度须超过 1 mm 的 TCP 到位容差")
    # 预抓取试验的下界按该段实际终点设定。夹持端点仅在验收范围到达下降段时检查。
    lowest = (
        geometry.grasp_tcp_z_base_m + geometry.pregrasp_clearance_m
        if until in ("open", "align", "pregrasp")
        else geometry.grasp_tcp_z_base_m
    )
    if not (
        geometry.table_z_base_m <= motion.workspace_min_m[2] <= lowest <= motion.workspace_max_m[2]
        and geometry.speed_pct <= motion.max_speed_pct
    ):
        raise ValueError("夹持高度、现场工作空间 Z 下界或抓取限速不一致")
    return GraspSite(motion, gripper, geometry)


def combined_ppo_site(site, observation_site):
    """提供臂接口所需的外包范围。执行仍逐段检查两个原始范围。"""
    low, high = site.motion, observation_site.motion
    if not np.isclose(site.geometry.table_z_base_m, observation_site.geometry.table_z_base_m, atol=0.001, rtol=0):
        raise MotionSafetyError('观察与夹持配置须使用同一现场桌面基准')
    lower = np.minimum(low.workspace_min_m, high.workspace_min_m)
    upper = np.maximum(low.workspace_max_m, high.workspace_max_m)
    common_low = np.maximum(low.workspace_min_m, high.workspace_min_m)
    common_high = np.minimum(low.workspace_max_m, high.workspace_max_m)
    if np.any(common_low >= common_high):
        raise MotionSafetyError('观察与夹持工作空间需要有共同范围')
    motion = replace(
        low,
        workspace_min_m=lower,
        workspace_max_m=upper,
        max_speed_pct=min(low.max_speed_pct, high.max_speed_pct),
        max_linear_speed_m_s=min(low.max_linear_speed_m_s, high.max_linear_speed_m_s),
        max_step_m=min(low.max_step_m, high.max_step_m),
        completion_timeout_s=min(low.completion_timeout_s, high.completion_timeout_s),
        max_path_error_m=min(low.max_path_error_m, high.max_path_error_m),
    )
    return replace(site, motion=motion)


def _tool_tilt_deg(rotation):
    return float(np.rad2deg(np.arccos(np.clip(-rotation[2, 2], -1.0, 1.0))))


def _jaw_angle(rotation, yaws, axis):
    jaw_yaw = np.arctan2(rotation[1, axis], rotation[0, axis])
    # 方块四边等价，取与夹紧方向最近的一条，无需在接近时旋转。
    d_yaw = (np.asarray(yaws) - jaw_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    if not d_yaw.size or not np.isfinite(d_yaw).all():
        raise MotionSafetyError("缺少可靠的方块边方向")
    return float(np.max(abs(d_yaw)))


def inspect_grasp_observation(estimate, table_z_m, edge_m):
    """只读记录验收所需的高度、XY 偏移、朝向与定位离散。"""
    tcp = estimate.T_base_tcp
    rotation = tcp[:3, :3]
    jaw_errors = (
        {axis: float(np.rad2deg(_jaw_angle(rotation, estimate.yaw_rad, i))) for i, axis in enumerate(("x", "y"))}
        if estimate.yaw_rad
        else None
    )
    return dict(
        cube_center_m=estimate.center_m.tolist(),
        detections=estimate.detections,
        frames=estimate.frames,
        spread_m=estimate.spread_m,
        tcp_m=tcp[:3, 3].tolist(),
        tcp_rotation_base=rotation.tolist(),
        vertical_tcp_tilt_deg=_tool_tilt_deg(rotation),
        signed_cube_z_error_m=float(estimate.center_m[2] - (table_z_m + edge_m / 2)),
        target_minus_tcp_xy_m=(estimate.center_m[:2] - tcp[:2, 3]).tolist(),
        gripper_edge_error_deg_by_tcp_axis=jaw_errors,
    )


def validate_ppo_site(policy, site, calibration):
    """打开设备前，确认现场标定和观察位限界可用于此检查点。"""
    hsv = ((policy.config.vision_hsv_low, policy.config.vision_hsv_high),)
    if (
        calibration.checksum() != policy.calibration.checksum()
        or calibration.hsv_ranges != hsv
        or calibration.camera_parent != "tcp"
        or calibration.camera_serial != REALMAN_TABLETOP.camera_serial
    ):
        raise ValueError("现场视觉标定与检查点不一致")
    site.motion.require_in_workspace(policy.start_tcp_base_m, "PPO 观察位")
    if site.geometry.closing_axis_tcp != REALMAN_TABLETOP.gripper_closing_axis_tcp:
        raise ValueError("现场夹紧轴与迁移场景不一致")


def require_policy_camera(camera):
    intrinsics = np.asarray(camera.intrinsics, dtype=float)
    if intrinsics.shape != (3, 3) or not np.allclose(
        intrinsics, REALMAN_TABLETOP.camera_intrinsics, atol=0.001, rtol=0
    ):
        raise HardwareError("D435 彩色内参与训练检查点不一致")


class _StationaryPolicyDetector:
    """优先使用策略检测器，异常时从同一帧的实测深度恢复静止顶面。"""

    def __init__(self, primary, upright, *, table_z_m, edge_m, max_z_error_m):
        self.primary = primary
        self.upright = upright
        self.center_z_m = table_z_m + edge_m / 2
        self.max_z_error_m = max_z_error_m
        top_z_m = table_z_m + edge_m
        self.top_z_bounds_m = (top_z_m - max_z_error_m, top_z_m + max_z_error_m)
        self.mask = None

    def detect(self, frame):
        detected = self.primary.detect(frame)
        if detected is not None and abs(detected.position_m[2] - self.center_z_m) <= self.max_z_error_m:
            self.mask = self.primary.mask
            return detected
        detected = self.upright.detect(frame, top_z_bounds_m=self.top_z_bounds_m)
        self.mask = self.upright.mask
        return detected


def capture_policy_target(config, site, calibration, arm, camera, *, tracker=None):
    localizer = RealCubeLocalizer(
        calibration, timeout_s=config.vision_timeout, max_pose_window_s=config.vision_timeout, outline_yaw=True
    )
    tracker = make_visual_tracker(config) if tracker is None else tracker
    primary = tracker.detector
    geometry = site.geometry
    detector = _StationaryPolicyDetector(
        primary,
        localizer.detector,
        table_z_m=geometry.table_z_base_m,
        edge_m=calibration.cube_edge_m,
        max_z_error_m=geometry.max_visual_z_error_m,
    )
    localizer.tracker = tracker
    localizer.detector = tracker.detector = detector
    try:
        estimate = localizer.estimate_stationary(
            camera, arm, max_spread_m=geometry.max_target_shift_m, frames=5, min_detections=5, max_frames=20
        )
    finally:
        tracker.detector = primary
    return estimate, tracker


def assess_policy_target(policy, site, calibration, tcp, estimate, tracker, *, pregrasp_tcp_base_m=None):
    config, geometry = policy.config, site.geometry
    measured = inspect_grasp_observation(estimate, geometry.table_z_base_m, calibration.cube_edge_m)
    latest = tracker.state(monotonic())
    last_center = latest["position_m"]
    cube_xy_offset = float(np.linalg.norm(last_center[:2] - config.object_xy))
    cube_z_error = float(last_center[2] - (geometry.table_z_base_m + calibration.cube_edge_m / 2))
    expected_tcp = policy.start_tcp_base_m if pregrasp_tcp_base_m is None else pregrasp_tcp_base_m
    start_distance = float(np.linalg.norm(tcp[:3, 3] - expected_tcp))
    start_rotation_error = float(np.max(abs(tcp[:3, :3] - policy.start_rotation_base)))
    fixed_pose = start_distance <= 0.001 and start_rotation_error <= 0.005
    pairing_distance = float(np.linalg.norm(tcp[:3, 3] - estimate.T_base_tcp[:3, 3]))
    pairing_rotation_error = float(np.max(abs(tcp[:3, :3] - estimate.T_base_tcp[:3, :3])))
    still_paired = pairing_distance <= 0.001 and pairing_rotation_error <= 0.003
    tilt = measured["vertical_tcp_tilt_deg"]
    jaw_errors = measured["gripper_edge_error_deg_by_tcp_axis"]
    jaw_angle = jaw_errors[geometry.closing_axis_tcp] if jaw_errors is not None else None
    age = latest.get("age")
    vision_rejections = []
    if not latest["visible"]:
        vision_rejections.append("最后一帧未检测到方块")
    if latest["expired"]:
        age_detail = f"{age * 1000:.1f} ms，" if age is not None else ""
        vision_rejections.append(f"最后一帧已过期（{age_detail}限值 {config.vision_timeout * 1000:g} ms）")
    if not still_paired:
        vision_rejections.append(
            f"拍摄后 TCP 偏移 {pairing_distance * 1000:.2f} mm（限值 1 mm），"
            f"旋转矩阵差 {pairing_rotation_error:.5f}（限值 0.003）"
        )
    if not cube_xy_offset <= config.object_radius:
        vision_rejections.append(
            f"方块距采样中心 {cube_xy_offset * 1000:.2f} mm（限值 {config.object_radius * 1000:g} mm）"
        )
    if not abs(cube_z_error) <= geometry.max_visual_z_error_m:
        vision_rejections.append(
            f"视觉方块高度偏差 {cube_z_error * 1000:+.2f} mm" f"（限值 ±{geometry.max_visual_z_error_m * 1000:g} mm）"
        )
    if not tilt <= geometry.max_tool_tilt_deg:
        vision_rejections.append(f"腕部俯视倾角 {tilt:.2f}°（限值 {geometry.max_tool_tilt_deg:g}°）")
    if jaw_angle is None:
        vision_rejections.append("缺少方块边方向")
    elif not jaw_angle <= geometry.max_jaw_yaw_error_deg:
        vision_rejections.append(f"夹紧轴与方块边夹角 {jaw_angle:.2f}°（限值 {geometry.max_jaw_yaw_error_deg:g}°）")
    start_rejections = vision_rejections.copy()
    if not fixed_pose:
        expected_pose = "固定观察位" if pregrasp_tcp_base_m is None else "预夹取位"
        start_rejections.append(
            f"TCP 离{expected_pose} {start_distance * 1000:.2f} mm（限值 1 mm），"
            f"旋转矩阵差 {start_rotation_error:.5f}（限值 0.005）"
        )
    pose_report = (
        dict(
            training_tcp_base_m=expected_tcp.tolist(),
            tcp_distance_from_training_observation_m=start_distance,
            observation_pose_accepted=bool(fixed_pose),
        )
        if pregrasp_tcp_base_m is None
        else dict(
            pregrasp_tcp_base_m=expected_tcp.tolist(),
            tcp_distance_from_pregrasp_m=start_distance,
            pregrasp_pose_accepted=bool(fixed_pose),
        )
    )
    return dict(
        measured_tcp_base_m=tcp[:3, 3].tolist(),
        **pose_report,
        final_frame_accepted=not vision_rejections,
        final_frame_age_s=age,
        final_frame_fresh=bool(latest["visible"] and not latest["expired"]),
        tcp_still_paired=bool(still_paired),
        final_cube_center_base_m=last_center.tolist(),
        final_cube_xy_from_sampling_center_m=cube_xy_offset,
        final_cube_z_error_m=cube_z_error,
        stationary_batch=measured,
        start_rejections=start_rejections,
    )


def assess_policy_waypoints(site, regions, center, *, lift_height_m=None):
    """从同一方块中心生成各段目标，并检查各目标高度的现场 XY 范围。"""
    geometry = site.geometry
    grasp_z = geometry.grasp_tcp_z_base_m
    xyz = {
        "pregrasp_tcp_base_m": [*center[:2], grasp_z + geometry.pregrasp_clearance_m],
    }
    names = ["预夹取位"]
    if lift_height_m is not None:
        xyz.update(grasp_tcp_base_m=[*center[:2], grasp_z], lift_tcp_base_m=[*center[:2], grasp_z + lift_height_m])
        names.extend(("夹持位", "抬升位"))
    rejections = []
    for label, point in zip(names, xyz.values(), strict=True):
        x, y, z = point
        slices = [region for region in regions if region.workspace_min_m[2] <= z <= region.workspace_max_m[2]]
        if any(
            region.workspace_min_m[0] <= x <= region.workspace_max_m[0]
            and region.workspace_min_m[1] <= y <= region.workspace_max_m[1]
            for region in slices
        ):
            continue
        target_mm = np.round(1000 * np.asarray(point), 2).tolist()
        ranges = [
            f'X [{region.workspace_min_m[0] * 1000:.2f}, {region.workspace_max_m[0] * 1000:.2f}]，'
            f'Y [{region.workspace_min_m[1] * 1000:.2f}, {region.workspace_max_m[1] * 1000:.2f}]'
            for region in slices
        ]
        detail = ('该高度允许 ' + ' 或 '.join(ranges) + ' mm') if ranges else '该高度超出现场工作空间'
        rejections.append(f'{label} Base TCP {target_mm} mm 超出现场范围，{detail}')
    return xyz, rejections


def collect_ppo_preflight(policy, site, calibration, arm, gripper, camera, *, warm_up):
    """只读取现场交接状态。"""
    require_grip_plus(arm)
    arm.check_motion_ready()
    gripper.verify_ready(gripper.read_state())
    require_policy_camera(camera)
    warm_up(camera)
    estimate, tracker = capture_policy_target(policy.config, site, calibration, arm, camera)
    frames = require_grip_plus(arm)
    state = arm.check_motion_ready()
    collision_stage = arm.read_collision_stage()
    jaw = gripper.verify_ready(gripper.read_state())
    if collision_stage == 0:
        raise HardwareError("控制器的动力学碰撞防护关闭")
    tcp = state.T_base_flange @ site.motion.T_flange_tcp
    return dict(
        status="ppo_preflight_complete",
        scope="read_only",
        motion_sent=False,
        ready_for_live_motion=False,
        controller=arm.identity,
        frames=frames,
        collision_stage=collision_stage,
        gripper_raw=asdict(jaw),
        checkpoint=str(policy.checkpoint),
        checkpoint_sha256=policy.checkpoint_sha256,
        control_period_s=policy.config.control_period,
        initial_jaw_reference_m=policy.config.initial_width,
        **assess_policy_target(policy, site, calibration, tcp, estimate, tracker),
        blockers=[
            "synchronized_si_proprioception_and_execution_feedback",
            "measured_gripper_gap_command_mapping",
            "commissioned_motion_transport_and_fault_stop",
        ],
    )


def measure_stopped_lift(policy, site, arm, gripper, camera, initial_center):
    """以独立视觉读回记录停稳后的离台估计和连续观测时间。"""
    config = policy.config
    localizer = RealCubeLocalizer(
        policy.calibration, timeout_s=config.vision_timeout, max_pose_window_s=config.vision_timeout
    )
    localizer.tracker = make_visual_tracker(config)
    localizer.detector = localizer.tracker.detector
    lift_height = config.lift_height
    min_clearance = lift_height - config.height_tolerance
    table_center = site.geometry.table_z_base_m + policy.calibration.cube_edge_m / 2
    before = gripper.require_holding()
    deadline = monotonic() + config.hold_seconds + 1.5
    began = last = None
    longest = 0.0
    clearances = []
    while monotonic() < deadline:
        observation = localizer.capture(camera, arm)
        state = observation.tracking
        if state is None or not state['visible'] or state['confidence'] < 0.85:
            began = last = None
            continue
        center = state['position_m']
        clearance = float(center[2] - table_center)
        clearances.append(clearance)
        offset = np.linalg.norm(center[:2] - initial_center[:2])
        if clearance < min_clearance or offset > site.geometry.max_target_shift_m:
            began = last = None
            continue
        stamp = observation.sample.timing.host_received_s
        if last is None or stamp - last > config.vision_timeout:
            began = stamp
        last = stamp
        longest = max(longest, stamp - began)
        if longest >= config.hold_seconds:
            break
    after = gripper.require_holding()
    return dict(
        status='stopped_lift_measured' if clearances else 'cube_not_visible',
        clearance_estimate_m=float(np.median(clearances)) if clearances else None,
        samples=len(clearances),
        longest_visible_hold_s=longest,
        clearance_target_m=min_clearance,
        required_hold_s=config.hold_seconds,
        start_grip=asdict(before),
        end_grip=asdict(after),
    )


START_GAP_TOLERANCE_M = 0.001


def validate_observation_setup(policy, site, *, require_zero_path=False):
    scene = WorkcellCollision(policy.config)
    table_z = scene.table_height - scene.base_position[2]
    if not np.isclose(table_z, site.geometry.table_z_base_m, atol=0.001, rtol=0):
        raise MotionSafetyError('准备路径的模型台面高度与现场基准不符')
    scene.set_jaw_width(policy.config.initial_width)
    return scene, observation_solution(scene, require_zero_path=require_zero_path)[0]


def _require_empty_jaw(gripper, site):
    jaw = gripper.verify_ready(gripper.read_state())
    if jaw.mode not in JAW_IDLE_MODES or abs(jaw.force_g) >= site.gripper.held_force_g[0]:
        raise MotionSafetyError(f'传统启动需要停稳、无物的夹爪 · {jaw}')
    return jaw


def _startup_jaw_widths(jaw, gaps, site):
    if jaw.mode == 1 and site.gripper.open_feedback_raw[0] <= jaw.opening_raw <= site.gripper.open_feedback_raw[1]:
        return (site.geometry.jaw_open_gap_m,)
    if jaw.mode == 2 and jaw.opening_raw == site.gripper.empty_closed_feedback_raw:
        return (0.0,)
    widths = [gaps.gap_from_feedback(jaw.opening_raw, direction) for direction in ('opening', 'closing')]
    return tuple(sorted(set(widths)))


def _require_jaw_sweep(scene, joints, low, high):
    samples = max(2, int(np.ceil((high - low) / 0.005)) + 1)
    for width in np.linspace(low, high, samples):
        scene.set_jaw_width(width)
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
    require_grip_plus(arm)
    start = arm.motion_snapshot()
    if start.tcp[2] > site.geometry.grasp_tcp_z_base_m + 0.001 or not np.allclose(
        start.rotation, policy.start_rotation_base, atol=0.005, rtol=0
    ):
        raise MotionSafetyError('原位张开需要停在工位夹持高度和抓取腕姿')
    gripper = RealManGripper(arm, limits=site.gripper)
    jaw = gripper.verify_ready(gripper.read_state())
    if abs(jaw.force_g) > site.gripper.held_force_g[1]:
        raise MotionSafetyError('原位张开前夹爪力读回超出工位限值')
    scene, _ = workcell
    joints = np.deg2rad(start.state.joint_deg)
    xyz, rotation = scene.kinematics.fk(joints)
    if np.linalg.norm(xyz - scene.base_position - start.tcp) > 0.001 or not np.allclose(
        rotation, start.rotation, atol=0.005, rtol=0
    ):
        raise MotionSafetyError('原位张开时真机位姿与碰撞模型不一致')
    width = policy.config.initial_width
    widths = (*_startup_jaw_widths(jaw, gaps, site), width)
    _require_jaw_sweep(scene, joints, min(widths), max(widths))

    def released(state):
        return abs(state.force_g) < site.gripper.held_force_g[0] and _jaw_at_gap(state, gaps, width, 'opening')

    arm.require_same_start(start, arm.motion_snapshot())
    return gripper.prepare_position(gaps.command_for_gap(width, 'opening'), reached=released)


@dataclass(frozen=True)
class ObservationApproach:
    mode: str
    start: MotionSnapshot
    jaw: GripperState
    waypoints_deg: tuple[np.ndarray, ...]
    motion: MotionLimits
    edge_is_safe: Callable[[np.ndarray, np.ndarray], bool]
    jaw_widths_m: tuple[float, ...]
    check_jaw_sweep: Callable[[np.ndarray], None]

    def report(self):
        return dict(
            preparation=self.mode,
            start_joint_deg=self.start.state.joint_deg.tolist(),
            start_tcp_base_m=self.start.tcp.tolist(),
            gripper=asdict(self.jaw),
            waypoints_joint_deg=[point.tolist() for point in self.waypoints_deg],
            speed_pct=self.motion.max_speed_pct,
            max_tcp_speed_m_s=self.motion.max_linear_speed_m_s,
            workspace_min_m=list(self.motion.workspace_min_m),
            workspace_max_m=list(self.motion.workspace_max_m),
        )


def plan_ppo_start(policy, site, arm, gaps, *, workcell, motion=None, from_zero=False, resume_zero=False):
    """只读测量当前停点，优先直达，可绕过工位中已建模的障碍。"""
    require_grip_plus(arm)
    start = arm.motion_snapshot(check_workspace=False)
    if motion is not None:
        motion = replace(
            motion,
            max_speed_pct=min(motion.max_speed_pct, 2),
            max_linear_speed_m_s=min(motion.max_linear_speed_m_s, 0.10),
        )
    scene, goal = workcell
    joints = np.deg2rad(start.state.joint_deg)
    pos, rotation = scene.kinematics.fk(joints)
    if np.linalg.norm(pos - scene.base_position - start.tcp) > 0.001 or not np.allclose(
        rotation, start.rotation, atol=0.005, rtol=0
    ):
        raise MotionSafetyError('实际起点与准备路径模型的 FK 不一致')

    goal_deg = np.rad2deg(goal)
    if from_zero and np.max(abs(start.state.joint_deg)) > 0.05:
        raise MotionSafetyError('指定零位启动时，六轴须停在零位（各轴 ±0.05°）')
    if resume_zero:
        progress = float(start.state.joint_deg @ goal_deg / (goal_deg @ goal_deg))
        if not 0.0 < progress < 1.0 or np.max(abs(start.state.joint_deg - progress * goal_deg)) > 0.05:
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
            scene.set_jaw_width(width)
            if any(not scene.reference_is_safe(sample, held=False)[0] for sample in samples):
                return False
        return True

    at_observation = np.linalg.norm(start.tcp - policy.start_tcp_base_m) <= 0.001 and np.allclose(
        start.rotation, policy.start_rotation_base, atol=0.005, rtol=0
    )
    if at_observation:
        mode, route = 'already_at_observation', []
    elif from_zero or resume_zero:
        mode, route = ('resumed_zero_joint_path' if resume_zero else 'zero_joint_path'), [goal]
        if not edge_is_safe(joints, goal):
            raise MotionSafetyError('已指定的零位路径未通过当前工位几何预检')
    else:
        mode, route = find_observation_route(joints, goal, low, high, edge_is_safe)
        if mode is None:
            raise MotionSafetyError(
                '未找到经过工位碰撞预检的观察位路径 · ' f'当前关节角 {start.state.joint_deg.tolist()}°'
            )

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
        margin = 0.005
        motion = replace(
            site.motion,
            workspace_min_m=path_xyz.min(axis=0) - margin,
            workspace_max_m=path_xyz.max(axis=0) + margin,
            max_speed_pct=2,
            max_linear_speed_m_s=0.10,
            completion_timeout_s=150.0,
        )
    return ObservationApproach(
        mode, start, jaw, tuple(np.rad2deg(q) for q in route), motion, edge_is_safe, jaw_widths, check_jaw_sweep
    )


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
        snapshot = arm.motion_snapshot()
        arm.require_same_start(plan.start, snapshot)
        verify_jaw()
        if plan.waypoints_deg:
            arm.move_joint_path(
                plan.waypoints_deg,
                speed_pct=plan.motion.max_speed_pct,
                action=action,
                preflight=verify_segment,
                interlock=verify_jaw,
                record=record,
            )
        observation = arm.motion_snapshot()
        if np.linalg.norm(observation.tcp - target) > 0.001 or not np.allclose(
            observation.rotation, wrist, atol=0.005, rtol=0
        ):
            raise MotionSafetyError('传统启动结束时实测 TCP 未达到固定观察位')
        plan.check_jaw_sweep(np.deg2rad(observation.state.joint_deg))
        direction = 'opening' if plan.jaw_widths_m[-1] < width else 'closing'

        def jaw_prepared(jaw):
            if jaw.mode == 6 or abs(jaw.force_g) >= site.gripper.held_force_g[0]:
                raise MotionSafetyError('观察位夹爪准备出现力控停止或异常受力')
            return _jaw_at_gap(jaw, gaps, width, direction)

        jaw = gripper.prepare_position(gaps.command_for_gap(width, direction), reached=jaw_prepared)
        if (
            not jaw_prepared(jaw)
            or abs(gaps.gap_from_feedback(jaw.opening_raw, 'closing') - width) > START_GAP_TOLERANCE_M
        ):
            raise MotionSafetyError('观察位夹距停点未匹配策略的初始米制开口')
    return dict(
        status='ppo_start_prepared',
        tcp_base_m=observation.tcp.tolist(),
        joints_deg=observation.state.joint_deg.tolist(),
        preparation=plan.mode,
        gripper=asdict(jaw),
        gripper_width_m=gaps.gap_from_feedback(jaw.opening_raw, 'closing'),
    )
