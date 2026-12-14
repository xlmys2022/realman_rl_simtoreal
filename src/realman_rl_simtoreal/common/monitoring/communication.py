"""臂爪通信时序统计及独立只读诊断。"""

from dataclasses import asdict
from time import monotonic, sleep

import numpy as np

from ...hardware import HardwareError
from ...hardware.gripper import RealManGripper
from ...robot.model.realman_config import REALMAN_TABLETOP


def _query(read, clock):
    started = clock()
    try:
        state = read()
        error = None
    except (HardwareError, OSError) as exc:
        state = None
        error = f"{type(exc).__name__}: {exc}"
    return state, [started, clock()], error


def _controller_snapshot(arm, clock):
    snapshot = {}
    errors = {}
    for key, read in (
        ("frames", arm.read_frames),
        ("collision_stage", arm.read_collision_stage),
        ("max_line_speed_m_s", arm.read_max_line_speed),
    ):
        value, _, error = _query(read, clock)
        snapshot[key] = value
        if error:
            errors[key] = error
    snapshot["errors"] = errors
    return snapshot


def _arm_record(state, window, error):
    record = dict(host_call_window_s=window, error=error)
    if state is not None:
        record.update(
            joint_deg=state.joint_deg.tolist(),
            controller_pose_m_rad=state.controller_pose_m_rad.tolist(),
            T_base_flange=state.T_base_flange.tolist(),
            error_codes=state.error_codes,
            request_window_s=[state.request_start_s, state.request_end_s],
            timestamp_s=state.timestamp_s,
        )
    return record


def latency_distribution(values):
    if not values:
        return None
    return dict(p50_s=float(np.percentile(values, 50)), p95_s=float(np.percentile(values, 95)),
                max_s=float(max(values)))


def collect_communication_telemetry(arm, gripper, *, cycles=120, period_s=.05, clock=monotonic, wait=sleep):
    """按策略周期测量查询时延和覆盖率。传入的两个设备只调用读接口。"""
    if type(cycles) is not int or cycles < 1:
        raise ValueError("采样周期数必须为正整数")
    if not np.isfinite(period_s) or period_s <= 0:
        raise ValueError("诊断采样周期须为有限正数（s）")
    before = _controller_snapshot(arm, clock)
    origin = clock()
    rows = []
    joint_origin = None
    peak_joint_drift = 0.
    for index in range(cycles):
        release = origin + index * period_s
        deadline = origin + (index + 1) * period_s
        now = clock()
        row = dict(index=index, scheduled_s=release, deadline_s=deadline)
        # 上一轮跨过的周期直接记为缺测。避免超时后补发 SDK 查询。
        if index and now > release:
            rows.append(dict(row, status="skipped", reason="previous_work_past_release", noticed_s=now))
            continue
        if now < release:
            wait(release - now)
        started = clock()
        if not release <= started < deadline:
            rows.append(dict(row, status="skipped", reason="wakeup_outside_cycle", noticed_s=started))
            continue
        arm_state, arm_window, arm_error = _query(arm.read_state, clock)
        if arm_window[1] < deadline:
            jaw_state, jaw_window, jaw_error = _query(gripper.read_state, clock)
        else:
            jaw_state, jaw_window, jaw_error = None, None, "arm_query_overran"
        ended = clock()
        jaw = dict(host_call_window_s=jaw_window, error=jaw_error)
        jaw_ready = False
        if jaw_state is not None:
            jaw.update(asdict(jaw_state))
            try:
                RealManGripper.verify_ready(jaw_state)
                jaw_ready = True
            except HardwareError as exc:
                jaw["health_error"] = str(exc)
        if arm_state is not None:
            if joint_origin is None:
                joint_origin = arm_state.joint_deg.copy()
            peak_joint_drift = max(peak_joint_drift, float(np.max(np.abs(arm_state.joint_deg-joint_origin))))
        paired = arm_state is not None and jaw_state is not None
        healthy = paired and not any(arm_state.error_codes) and jaw_ready
        overrun = ended > deadline
        # SDK 时间为主机查询中点，不能当作控制器采样时钟。保留两段窗口和最坏跨距。
        rows.append(dict(
            row, status="sampled", started_s=started, finished_s=ended,
            start_lateness_s=started-release, elapsed_s=ended-started, overrun=overrun,
            arm=_arm_record(arm_state, arm_window, arm_error), gripper=jaw, paired=paired,
            midpoint_skew_s=abs(jaw_state.timestamp_s-arm_state.timestamp_s) if paired else None,
            pair_window_s=jaw_window[1]-arm_window[0] if paired else None,
            healthy=healthy, healthy_on_time=healthy and not overrun,
        ))
    after = _controller_snapshot(arm, clock)
    sampled = [row for row in rows if row["status"] == "sampled"]
    pairs = [row for row in sampled if row["paired"]]
    usable = sum(row["healthy_on_time"] for row in sampled)
    frames = before["frames"] or {}
    guards_reported = (
        not (before["errors"] or after["errors"]) and before == after
        and frames.get("work", {}).get("name") == "Base"
        and frames.get("tool", {}).get("name") == REALMAN_TABLETOP.tcp_name
        and before["collision_stage"] > 0
    )
    return dict(
        schema=1, scope="read_only_host_polling", clock="host_monotonic",
        identity=arm.identity, control_period_s=period_s,
        controller_before=before, controller_after=after, cycles=rows,
        summary=dict(
            requested_cycles=cycles, sampled_cycles=len(sampled), skipped_cycles=cycles-len(sampled),
            overrun_cycles=sum(row["overrun"] for row in sampled), paired_cycles=len(pairs),
            healthy_pairs=sum(row["healthy"] for row in pairs), healthy_on_time_cycles=usable,
            healthy_on_time_coverage=usable/cycles, controller_guards_reported=bool(guards_reported),
            peak_joint_drift_deg=peak_joint_drift if joint_origin is not None else None,
            cycle_latency=latency_distribution([row["elapsed_s"] for row in sampled]),
            pair_window=latency_distribution([row["pair_window_s"] for row in pairs]),
            midpoint_skew=latency_distribution([row["midpoint_skew_s"] for row in pairs]),
            read_only_check_passed=usable == cycles and bool(guards_reported),
        ),
    )
