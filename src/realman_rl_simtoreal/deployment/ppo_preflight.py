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


def collect_ppo_preflight(policy, site, calibration, arm, gripper, camera, *, warm_up):
    """只读取现场状态，复用原配对。检测通过时也不尝试生成策略输入或运动。"""
    config = policy.config
    _require_policy_frames(arm)
    arm.check_motion_ready()
    gripper.verify_ready(gripper.read_state())
    intrinsics = np.asarray(camera.intrinsics, dtype=float)
    if (intrinsics.shape != (3, 3)
            or not np.allclose(intrinsics, REALMAN_TABLETOP.camera_intrinsics, atol=.001, rtol=0)):
        raise HardwareError("D435 彩色内参与训练检查点不一致")
    warm_up(camera)

    # 保留已验收的静止配对流程，检测器换成此检查点的同源检测与时限。
    localizer = RealCubeLocalizer(calibration, timeout_s=config.vision_timeout,
                                 max_pose_window_s=config.vision_timeout, outline_yaw=True)
    localizer.tracker = make_visual_tracker(config)
    localizer.detector = localizer.tracker.detector
    geometry = site.geometry
    estimate = localizer.estimate_stationary(camera, arm, max_spread_m=geometry.max_target_shift_m)
    frames = _require_policy_frames(arm)
    state = arm.check_motion_ready()
    collision_stage = arm.read_collision_stage()
    jaw = gripper.verify_ready(gripper.read_state())
    if collision_stage == 0:
        raise HardwareError("控制器的动力学碰撞防护关闭")

    tcp = state.T_base_flange @ site.motion.T_flange_tcp
    measured = inspect_grasp_observation(estimate, geometry.table_z_base_m, calibration.cube_edge_m)
    latest = localizer.tracker.state(monotonic())
    last_center = latest["position_m"]
    cube_xy_offset = float(np.linalg.norm(last_center[:2] - config.object_xy))
    cube_z_error = float(last_center[2] - (geometry.table_z_base_m + calibration.cube_edge_m / 2))
    start_distance = float(np.linalg.norm(tcp[:3, 3] - policy.start_tcp_base_m))
    fixed_pose = (start_distance <= .001 and
                  np.allclose(tcp[:3, :3], policy.start_rotation_base, atol=.005, rtol=0))
    still_paired = (np.linalg.norm(tcp[:3, 3] - estimate.T_base_tcp[:3, 3]) <= .001 and
                    np.allclose(tcp[:3, :3], estimate.T_base_tcp[:3, :3], atol=.003, rtol=0))
    jaw_angle = measured["gripper_edge_error_deg_by_tcp_axis"]
    vision_accepted = (
        latest["visible"] and not latest["expired"] and still_paired
        and cube_xy_offset <= config.object_radius
        and abs(cube_z_error) <= geometry.max_visual_z_error_m
        and measured["vertical_tcp_tilt_deg"] <= geometry.max_tool_tilt_deg
        and jaw_angle is not None and jaw_angle[geometry.closing_axis_tcp] <= geometry.max_jaw_yaw_error_deg
    )
    return dict(status="ppo_preflight_complete", scope="read_only", motion_sent=False,
                ready_for_live_motion=False, controller=arm.identity, frames=frames,
                collision_stage=collision_stage, gripper_raw=asdict(jaw),
                checkpoint=str(policy.checkpoint), checkpoint_sha256=policy.checkpoint_sha256,
                control_period_s=config.control_period, initial_jaw_reference_m=config.initial_width,
                measured_tcp_base_m=tcp[:3, 3].tolist(), training_tcp_base_m=policy.start_tcp_base_m.tolist(),
                tcp_distance_from_training_observation_m=start_distance, observation_pose_accepted=bool(fixed_pose),
                final_frame_accepted=bool(vision_accepted), final_frame_fresh=bool(
                    latest["visible"] and not latest["expired"]),
                tcp_still_paired=bool(still_paired), final_cube_center_base_m=last_center.tolist(),
                final_cube_xy_from_sampling_center_m=cube_xy_offset, final_cube_z_error_m=cube_z_error,
                stationary_batch=measured,
                blockers=["synchronized_si_proprioception_and_execution_feedback",
                          "measured_gripper_gap_command_mapping",
                          "commissioned_motion_transport_and_fault_stop"])
