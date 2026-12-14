#!/usr/bin/env python3
"""核对真机静止 RGB-D 录像，按录制的 SI 本体样本运行只读 PPO。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from realman_rl_simtoreal.apps.cli.real_hardware import print_json
from realman_rl_simtoreal.robot.perception.calibration import CalibrationError
from realman_rl_simtoreal.hardware.gripper_calibration import load_gripper_calibration
from realman_rl_simtoreal.apps.deployment.policies import DEFAULT_PPO_CHECKPOINT, RealPPOShadow
from realman_rl_simtoreal.robot.perception.rgbd_recording import load_recording
from realman_rl_simtoreal.robot.model.realman_config import REALMAN_TABLETOP
from realman_rl_simtoreal.robot.perception.rgbd import RgbdFrame
from realman_rl_simtoreal.robot.model.state import CartesianFeedback
from realman_rl_simtoreal.tasks.grasp.policy_io import (
    JAW_WIDTH_SCALE_M, make_visual_tracker,
)
from realman_rl_simtoreal.common.artifacts import write_json
from realman_rl_simtoreal.robot.model.geometry import euler_matrix


def _frame_matches(frame, name, pose):
    value = np.asarray(frame.get('pose'), dtype=float)
    return frame.get('name') == name and value.shape == (6,) and np.allclose(value, pose, atol=1e-6, rtol=0)


def inspect_recording(path, config, calibration, *, stable_frames, spread_limit_m):
    rgb, depth, intrinsics, flanges, stamps, metadata, reported = load_recording(path, calibration, calibration)
    if (metadata.get('calibration_sha256') != calibration.checksum()
            or metadata.get('camera', {}).get('serial') != calibration.camera_serial
            or not np.allclose(intrinsics, REALMAN_TABLETOP.camera_intrinsics, atol=.001, rtol=0)):
        raise ValueError('录像需要和检查点一致的实测标定、D435 序列号及彩色内参')
    active = metadata.get('active_frames', {})
    work, tool = active.get('work', {}), active.get('tool', {})
    if (not _frame_matches(work, 'Base', [0.] * 6) or not _frame_matches(
            tool, REALMAN_TABLETOP.tcp_name, [0., 0., REALMAN_TABLETOP.flange_tcp_m, 0., 0., 0.])):
        raise ValueError('录像须在控制器 Base / Grip_plus 工作系和工具系下采集')
    count = len(stamps)
    if (count < stable_frames or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0)
            or reported is None or reported.shape != (count, 6) or not np.isfinite(reported).all()):
        raise ValueError('录像缺少完整递增的静止采样或控制器工具位姿')
    tracker = make_visual_tracker(config)
    centers = []
    last_frame = None
    for color, distances, flange, stamp in zip(rgb, depth, flanges, stamps, strict=True):
        frame = RgbdFrame(color, distances, intrinsics, calibration.camera_to_base(flange), float(stamp))
        found = tracker.update(frame)
        centers.append(found.position_m if found is not None else None)
        last_frame = frame
    all_valid = np.asarray([p for p in centers if p is not None])
    tail = centers[-stable_frames:]
    stable = all(p is not None for p in tail)
    spread = None
    if stable:
        spread = float(np.max(np.linalg.norm(tail-np.median(tail, axis=0), axis=1)))
    tcp_poses = flanges @ calibration.T_flange_tcp
    tcp_xyz = tcp_poses[:, :3, 3]
    tcp_span = float(np.max(np.linalg.norm(tcp_xyz[-stable_frames:]-tcp_xyz[-1], axis=1)))
    fk_error = float(np.max(np.linalg.norm(reported[:, :3]-tcp_xyz, axis=1)))
    fw_rotation = np.asarray([euler_matrix(pose[3:]) for pose in reported])
    rotation_fk_error = float(np.max(abs(fw_rotation-tcp_poses[:, :3, :3])))
    tcp_rotation_span = float(np.max(abs(tcp_poses[-stable_frames:, :3, :3]-tcp_poses[-1, :3, :3])))
    tail_center = tail[-1]
    cube_offset = None if tail_center is None else float(np.linalg.norm(tail_center[:2]-config.object_xy))
    accepted = (stable and spread <= spread_limit_m and fk_error <= .001 and rotation_fk_error <= .005 and tcp_span <= .001
                and tcp_rotation_span <= .003 and cube_offset <= config.object_radius)
    return dict(file=str(path.resolve()), samples=count, detections=len(all_valid),
                entire_batch_spread_m=(float(np.max(np.linalg.norm(all_valid-np.median(all_valid, axis=0), axis=1)))
                                       if len(all_valid) else None),
                stable_tail_frames=stable_frames, stable_tail_spread_m=spread,
                spread_limit_m=spread_limit_m, raw_gripper_snapshot=metadata.get('gripper'),
                max_tcp_fk_error_m=fk_error, max_rotation_element_fk_error=rotation_fk_error, tail_tcp_span_m=tcp_span,
                selected_camera_timestamp_s=float(stamps[-1]) if accepted else None,
                selected_cube_center_base_m=tail_center.tolist() if accepted else None,
                last_tcp_base_m=tcp_xyz[-1].tolist(), last_tcp_rotation_base=tcp_poses[-1, :3, :3].tolist(),
                last_cube_xy_from_sampling_center_m=cube_offset, frame_accepted=bool(accepted),
                camera_geometry='vision_corrected_to_controller_base'), last_frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_PPO_CHECKPOINT)
    parser.add_argument('--recording', required=True, type=Path)
    parser.add_argument('--stable-frames', type=int, default=5)
    parser.add_argument('--spread-limit-mm', type=float, required=True, help='本次静止录像判定限值')
    parser.add_argument('--samples', type=Path, help='同录制时钟的实测 SI 本体样本 JSONL')
    parser.add_argument('--cycle-tolerance-ms', type=float, default=5., help='回放时间网格审核容差')
    parser.add_argument('--gripper-calibration', type=Path, help='可选的现场夹距测量文件')
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.json.exists() or args.stable_frames < 3 or not 0 < args.spread_limit_mm < np.inf:
        parser.error('需要新的报告文件、至少三帧静止样本和正的离散限值')
    try:
        policy = RealPPOShadow(args.model, cycle_tolerance_s=args.cycle_tolerance_ms / 1000)
        config = policy.config
        calibration = policy.calibration
        startup, frame = inspect_recording(args.recording, config, calibration, stable_frames=args.stable_frames,
                                           spread_limit_m=args.spread_limit_mm / 1000)
        startup['tcp_distance_from_training_observation_m'] = float(
            np.linalg.norm(startup['last_tcp_base_m']-policy.start_tcp_base_m))
        startup['matches_training_observation_pose'] = (
            startup['tcp_distance_from_training_observation_m'] <= .001 and np.allclose(
                startup['last_tcp_rotation_base'], policy.start_rotation_base, atol=.005, rtol=0))
        report = dict(checkpoint=str(policy.checkpoint), checkpoint_sha256=policy.checkpoint_sha256,
                      calibration_sha256=calibration.checksum(), scope='read_only', motion_sent=False,
                      ready_for_live_motion=False, shadow_hold_estimated=False,
                      control_period_s=config.control_period, startup=startup, requests=[])
        if args.gripper_calibration is not None:
            gaps = load_gripper_calibration(args.gripper_calibration)
            gaps.require_coverage(config.jaw_margin, JAW_WIDTH_SCALE_M-config.jaw_margin)
            report['measured_gripper_feedback_coverage'] = True
            try:
                gaps.require_coverage(config.jaw_margin, JAW_WIDTH_SCALE_M-config.jaw_margin, require_commands=True)
            except CalibrationError as exc:
                report['gripper_command_mapping_error'] = str(exc)
        if args.samples is not None and startup['frame_accepted']:
            if not startup['matches_training_observation_pose']:
                raise ValueError('施加本体样本前须核对训练观察位和固定腕姿')
            with args.samples.open(encoding='utf-8') as stream:
                for line in stream:
                    sample = CartesianFeedback(**json.loads(line))
                    if not report['requests']:
                        if np.linalg.norm(sample.tcp_base_m-startup['last_tcp_base_m']) > .001:
                            raise ValueError('首条本体样本 TCP 与锁存帧的机械臂状态不匹配')
                        result = policy.start(frame, sample, tcp_rotation_base=startup['last_tcp_rotation_base'])
                    else:
                        result = policy.step(sample)
                    report['requests'].append(result)
                    if result['status'] != 'policy_request':
                        break
            if not report['requests']:
                raise ValueError('本体文件未提供有效周期')
        report['shadow_hold_estimated'] = bool(report['requests'] and
            report['requests'][-1]['status'] == 'hold_estimated_requires_independent_confirmation')
        report['missing_for_live_motion'] = ['qualified_arm_and_gripper_stream_with_watchdog_and_stop']
        if not report['requests']:
            report['missing_for_live_motion'].append(
                'synchronized_si_proprioception_with_accepted_tcp_jaw_references_and_ik_fraction')
        if args.gripper_calibration is None:
            report['missing_for_live_motion'].append('field_measured_gripper_gap_mapping')
        elif 'gripper_command_mapping_error' in report:
            report['missing_for_live_motion'].append('field_measured_gripper_command_mapping')
        write_json(args.json, report, ensure_ascii=False)
        print_json(dict(report_path=str(args.json.resolve()), frame_accepted=startup['frame_accepted'],
                        matches_training_observation_pose=startup['matches_training_observation_pose'],
                        ready_for_live_motion=False, shadow_hold_estimated=report['shadow_hold_estimated'],
                        policy_cycles=len(report['requests']), missing_for_live_motion=report['missing_for_live_motion']))
        return 0 if startup['frame_accepted'] else 2
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        print(f'PPO 影子回放停止 · {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
