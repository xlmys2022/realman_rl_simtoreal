#!/usr/bin/env python3
"""持物自由空间测力。默认仅显示静止回读；--execute 经现场确认后自动旋转、采样及返回。"""

import argparse
from time import monotonic, sleep

import numpy as np

from realman_rl_simtoreal.control import rotation_matrix
from realman_rl_simtoreal.deployment import insertion_command, print_json
from realman_rl_simtoreal.hardware.gripper import RealManGripper
from realman_rl_simtoreal.hardware.safety import InsertionGuard, MotionSafetyError
from realman_rl_simtoreal.hardware.servo import PoseStream, ToolForce, force_signature, task_pitch
from realman_rl_simtoreal.insertion import DOWN

ANGLES = [0, 3, -3, 6, -6, 'return']


def force_targets(snapshot, yaw_deg):
    # 默认取人工观察姿态工具 +X 的水平投影。正 Pitch 绕通道 +Y（垂直时的工具 -Y）。
    x = snapshot.rotation[:, 0]
    if yaw_deg is None and np.linalg.norm(x[:2]) < 0.1:
        raise ValueError('当前工具 X 轴接近竖直，请明确 --yaw-deg')
    yaw = np.arctan2(x[1], x[0]) if yaw_deg is None else np.deg2rad(yaw_deg)
    if not np.isfinite(yaw):
        raise ValueError('需要有限的插入方向角')
    axes = rotation_matrix([0., 0., yaw])
    targets = [(snapshot.tcp, axes @ rotation_matrix([0., np.deg2rad(a), 0.]) @ DOWN)
               for a in ANGLES[:-1]]
    return targets + [(snapshot.tcp, snapshot.rotation)]


def analyze(site, initial, groups):
    """统计每个姿态的静态分布，比较回零漂移。只在漂移超过本底时开启局部插值。"""
    if len(groups) != len(ANGLES) or any(len(x) < round(4.5 / site.period) for x in groups):
        raise ValueError('停稳测力样本不足')
    alpha = ToolForce(site).alpha
    stats, medians, noise, failures = [], [], [], []
    for angle, samples in zip(ANGLES, groups):
        w = np.asarray(samples, float)
        if w.shape != (len(samples), 6) or not np.isfinite(w).all():
            raise ValueError('停稳测力数据无效')
        if not np.ptp(w, axis=0).any():
            failures.append(f'{angle} 姿态六维力读数冻结')
        median = np.median(w, axis=0)
        medians.append(median)
        residual = w - median
        filtered = np.zeros(6)
        values = []
        for row in residual:
            filtered += alpha * (row - filtered)
            values.append(filtered.copy())
        p99 = np.percentile(abs(np.array(values)), 99, axis=0)
        noise.append(p99)
        stats.append(dict(angle_deg=angle, samples=len(w), median=median.tolist(),
                          std=w.std(axis=0).tolist(), mad=np.median(abs(residual), axis=0).tolist(),
                          p95=np.percentile(abs(residual), 95, axis=0).tolist(),
                          p99=np.percentile(abs(residual), 99, axis=0).tolist(),
                          peak=abs(residual).max(axis=0).tolist(), filtered_p99=p99.tolist()))
    bias = np.array(medians)
    drift = bias[[4, 2, 0, 1, 3]] - bias[0]
    repeat = bias[-1] - np.median(initial, axis=0)
    floor = np.max(noise, axis=0)
    compensate = bool(np.any(abs(drift) > np.maximum(2 * floor, [0.02]*3 + [0.002]*3)))
    offsets = drift if compensate else np.zeros_like(drift)
    envelope = floor + abs(repeat) + abs(drift - offsets).max(axis=0)
    lateral = max(site.force['lateral_n'], 1.5 * envelope[0])
    if lateral >= site.force['stuck_n'] or envelope[2] >= site.force['onset_n']:
        failures.append('剩余噪声过大，无法区分接触和无接触')
    if np.linalg.norm(repeat[:3]) >= site.force['onset_n'] or np.linalg.norm(repeat[3:]) >= site.force['max_torque_nm'] / 2:
        failures.append('回到起点后零偏变化过大')
    if max(site.force['stuck_n'], site.force['relief_n']) >= site.force['max_force_n']:
        failures.append('接触判断值必须低于过载保护')
    return dict(status='force_test_failed' if failures else 'force_test_passed', failures=failures,
                signature=force_signature(site), angles_deg=ANGLES, poses=stats, return_delta=repeat.tolist(),
                pitch_grid_deg=[-6, -3, 0, 3, 6], drift=drift.tolist(), offsets=offsets.tolist(),
                compensate_pitch=compensate, recommended_lateral_n=float(lateral), axial_noise_n=float(envelope[2]))


def run_test(site, arm, snapshot, jaw, log, args, report):
    if not args.execute:
        if not 0 < args.seconds <= 120:
            raise ValueError('--seconds 范围为 (0, 120]')
        rows = []
        for i in range(max(1, round(args.seconds / site.period))):
            start = monotonic()
            state = arm.read_state()
            w, window = arm.read_force()
            grip = RealManGripper(arm).read_state()
            rows.append(w['tool_zero_force_data'])
            row = dict(joint_deg=state.joint_deg.tolist(), pose=state.controller_pose_m_rad.tolist(),
                       force_window_s=window, channels={k:v.tolist() for k,v in w.items()},
                       opening_raw=grip.opening_raw, mode=grip.mode, force_g=grip.force_g)
            log.record('monitor', **row)
            if i % 5 == 0:
                print_json(row)
            sleep(max(0., site.period - (monotonic() - start)))
        return dict(status='read_only', median_tool=np.median(rows, axis=0).tolist())

    targets = force_targets(snapshot, args.yaw_deg)
    guard = InsertionGuard(site, snapshot, site.jaw_width(jaw))
    guard.preview(targets)
    details = dict(angles_deg=ANGLES, targets=[r.tolist() for _, r in targets], tcp_m=snapshot.tcp.tolist(),
                   max_force_n=site.force['max_force_n'], max_torque_nm=site.force['max_torque_nm'])
    groups = []
    log.stage('force_preflight', **details)
    with PoseStream(arm, guard, jaw, log) as stream:
        stream.confirm('test_force', details)
        initial = stream.baseline()
        for angle, target in zip(ANGLES, targets):
            log.record('approach_pose', angle_deg=angle)
            stream.move(target)
            log.record('collect_pose', angle_deg=angle)
            rows = stream.stationary(5.)
            pitch = np.rad2deg(task_pitch(rows[-1].rotation))
            if angle != 'return' and abs(pitch - angle) > 0.15:
                raise MotionSafetyError('实测姿态偏离测力目标')
            groups.append([x.channels['tool_zero_force_data'] for x in rows])
            log.record('pose_complete', pitch_deg=float(pitch), samples=len(rows))
    return analyze(site, initial, groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yaw-deg', type=float, help='Base 中任务 X 轴方向，默认沿当前 TCP X 轴的水平投影')
    parser.add_argument('--seconds', type=float, default=2., help='只读观察秒数')
    return insertion_command(parser, argv, run_test, test=True)


if __name__ == '__main__':
    raise SystemExit(main())
