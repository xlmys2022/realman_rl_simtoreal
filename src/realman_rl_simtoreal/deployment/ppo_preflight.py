"""只读核对真机状态和单帧策略的现场交接条件。"""

from dataclasses import asdict
from time import monotonic

import numpy as np

from ..hardware import HardwareError
from ..hardware.realman_config import REALMAN_TABLETOP
from ..tasks.grasp.tabletop_policy_io import make_visual_tracker, vision_contract
from .real_grasp import inspect_grasp_observation
from .vision import RealCubeLocalizer


def validate_ppo_site(policy, site, calibration):
    """打开设备前，确认现场标定和观察位限界可用于此检查点。"""
    expected = vision_contract(policy.config)
    hsv = ((policy.config.vision_hsv_low, policy.config.vision_hsv_high),)
    if (calibration.checksum() != expected["calibration_sha256"] or calibration.hsv_ranges != hsv
            or calibration.camera_parent != "tcp" or calibration.camera_serial != REALMAN_TABLETOP.camera_serial):
        raise ValueError("现场视觉标定与检查点不一致")
    site.motion.require_in_workspace(policy.start_tcp_base_m, "PPO 观察位")
    if site.geometry.closing_axis_tcp != REALMAN_TABLETOP.gripper_closing_axis_tcp:
        raise ValueError("现场夹紧轴与迁移场景不一致")


def _require_policy_frames(arm):
    frames = arm.read_frames()
    # 分段动作允许 Arm_Tip；策略固定观测和反馈契约要求实际 Grip_plus。
    expected = {"work": ("Base", [0.] * 6),
                "tool": (REALMAN_TABLETOP.tcp_name, [0., 0., REALMAN_TABLETOP.flange_tcp_m, 0., 0., 0.])}
    for key, (name, pose) in expected.items():
        frame = frames.get(key, {})
        if not isinstance(frame, dict):
            raise HardwareError("控制器活动坐标系回包无效")
        value = np.asarray(frame.get("pose"), dtype=float)
        if frame.get("name") != name or value.shape != (6,) or not np.allclose(value, pose, atol=1e-6, rtol=0):
            raise HardwareError("PPO 预检需要控制器 Base 工作系和实测 Grip_plus 工具系")
    return frames


def require_policy_camera(camera):
    intrinsics = np.asarray(camera.intrinsics, dtype=float)
    if (intrinsics.shape != (3, 3)
            or not np.allclose(intrinsics, REALMAN_TABLETOP.camera_intrinsics, atol=.001, rtol=0)):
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
    localizer = RealCubeLocalizer(calibration, timeout_s=config.vision_timeout,
                                 max_pose_window_s=config.vision_timeout, outline_yaw=True)
    tracker = make_visual_tracker(config) if tracker is None else tracker
    primary = tracker.detector
    geometry = site.geometry
    detector = _StationaryPolicyDetector(primary, localizer.detector, table_z_m=geometry.table_z_base_m,
                                         edge_m=calibration.cube_edge_m, max_z_error_m=geometry.max_visual_z_error_m)
    localizer.tracker = tracker
    localizer.detector = tracker.detector = detector
    try:
        estimate = localizer.estimate_stationary(camera, arm, max_spread_m=geometry.max_target_shift_m,
                                                 frames=5, min_detections=5, max_frames=20)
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
    fixed_pose = start_distance <= .001 and start_rotation_error <= .005
    pairing_distance = float(np.linalg.norm(tcp[:3, 3] - estimate.T_base_tcp[:3, 3]))
    pairing_rotation_error = float(np.max(abs(tcp[:3, :3] - estimate.T_base_tcp[:3, :3])))
    still_paired = pairing_distance <= .001 and pairing_rotation_error <= .003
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
        vision_rejections.append(f"拍摄后 TCP 偏移 {pairing_distance * 1000:.2f} mm（限值 1 mm），"
                                 f"旋转矩阵差 {pairing_rotation_error:.5f}（限值 0.003）")
    if not cube_xy_offset <= config.object_radius:
        vision_rejections.append(f"方块距采样中心 {cube_xy_offset * 1000:.2f} mm（限值 {config.object_radius * 1000:g} mm）")
    if not abs(cube_z_error) <= geometry.max_visual_z_error_m:
        vision_rejections.append(f"视觉方块高度偏差 {cube_z_error * 1000:+.2f} mm"
                                 f"（限值 ±{geometry.max_visual_z_error_m * 1000:g} mm）")
    if not tilt <= geometry.max_tool_tilt_deg:
        vision_rejections.append(f"腕部俯视倾角 {tilt:.2f}°（限值 {geometry.max_tool_tilt_deg:g}°）")
    if jaw_angle is None:
        vision_rejections.append("缺少方块边方向")
    elif not jaw_angle <= geometry.max_jaw_yaw_error_deg:
        vision_rejections.append(f"夹紧轴与方块边夹角 {jaw_angle:.2f}°（限值 {geometry.max_jaw_yaw_error_deg:g}°）")
    start_rejections = vision_rejections.copy()
    if not fixed_pose:
        expected_pose = "固定观察位" if pregrasp_tcp_base_m is None else "预夹取位"
        start_rejections.append(f"TCP 离{expected_pose} {start_distance * 1000:.2f} mm（限值 1 mm），"
                                f"旋转矩阵差 {start_rotation_error:.5f}（限值 0.005）")
    pose_report = (dict(training_tcp_base_m=expected_tcp.tolist(),
                        tcp_distance_from_training_observation_m=start_distance, observation_pose_accepted=bool(fixed_pose))
                   if pregrasp_tcp_base_m is None else
                   dict(pregrasp_tcp_base_m=expected_tcp.tolist(), tcp_distance_from_pregrasp_m=start_distance,
                        pregrasp_pose_accepted=bool(fixed_pose)))
    return dict(measured_tcp_base_m=tcp[:3, 3].tolist(), **pose_report,
                final_frame_accepted=not vision_rejections, final_frame_age_s=age, final_frame_fresh=bool(
                    latest["visible"] and not latest["expired"]),
                tcp_still_paired=bool(still_paired), final_cube_center_base_m=last_center.tolist(),
                final_cube_xy_from_sampling_center_m=cube_xy_offset, final_cube_z_error_m=cube_z_error,
                stationary_batch=measured, start_rejections=start_rejections)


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
        if any(region.workspace_min_m[0] <= x <= region.workspace_max_m[0]
               and region.workspace_min_m[1] <= y <= region.workspace_max_m[1] for region in slices):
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
    _require_policy_frames(arm)
    arm.check_motion_ready()
    gripper.verify_ready(gripper.read_state())
    require_policy_camera(camera)
    warm_up(camera)
    estimate, tracker = capture_policy_target(policy.config, site, calibration, arm, camera)
    frames = _require_policy_frames(arm)
    state = arm.check_motion_ready()
    collision_stage = arm.read_collision_stage()
    jaw = gripper.verify_ready(gripper.read_state())
    if collision_stage == 0:
        raise HardwareError("控制器的动力学碰撞防护关闭")
    tcp = state.T_base_flange @ site.motion.T_flange_tcp
    return dict(status="ppo_preflight_complete", scope="read_only", motion_sent=False,
                ready_for_live_motion=False, controller=arm.identity, frames=frames,
                collision_stage=collision_stage, gripper_raw=asdict(jaw),
                checkpoint=str(policy.checkpoint), checkpoint_sha256=policy.checkpoint_sha256,
                control_period_s=policy.config.control_period, initial_jaw_reference_m=policy.config.initial_width,
                **assess_policy_target(policy, site, calibration, tcp, estimate, tracker),
                blockers=["synchronized_si_proprioception_and_execution_feedback",
                          "measured_gripper_gap_command_mapping",
                          "commissioned_motion_transport_and_fault_stop"])


def measure_stopped_lift(policy, site, arm, gripper, camera, initial_center):
    """以独立视觉读回记录停稳后的离台估计和连续观测时间。"""
    config = policy.config
    localizer = RealCubeLocalizer(policy.calibration, timeout_s=config.vision_timeout,
                                 max_pose_window_s=config.vision_timeout)
    localizer.tracker = make_visual_tracker(config)
    localizer.detector = localizer.tracker.detector
    lift_height = config.lift_height if config.success_height is None else config.success_height
    min_clearance = lift_height - config.height_tolerance
    table_center = site.geometry.table_z_base_m + policy.calibration.cube_edge_m / 2
    before = gripper.require_holding()
    deadline = monotonic() + config.hold_seconds + 1.5
    began = last = None
    longest = 0.
    clearances = []
    while monotonic() < deadline:
        observation = localizer.capture(camera, arm)
        state = observation.tracking
        if state is None or not state['visible'] or state['confidence'] < .85:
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
    return dict(status='stopped_lift_measured' if clearances else 'cube_not_visible',
                clearance_estimate_m=float(np.median(clearances)) if clearances else None,
                samples=len(clearances), longest_visible_hold_s=longest, clearance_target_m=min_clearance,
                required_hold_s=config.hold_seconds, start_grip=asdict(before), end_grip=asdict(after))
