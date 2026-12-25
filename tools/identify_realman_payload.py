#!/usr/bin/env python3
"""用 RML63II-6FB 原始六维力辨识末端静态质量和重心。"""

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic, sleep, time_ns

import numpy as np

from realman_rl_simtoreal import REAL_DATA, ROBOT_MODEL
from realman_rl_simtoreal.control import euler_matrix, transform, validate_transform
from realman_rl_simtoreal.hardware import HardwareError
from realman_rl_simtoreal.hardware.arm import RealManArm, add_arm_arguments


def print_json(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def write_json(path, value, *, ensure_ascii=True, allow_nan=False):
    """Write an indented JSON document; compatibility callers specify their flags."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=ensure_ascii, allow_nan=allow_nan) + '\n')


def append_json(path, value, *, ensure_ascii=True, allow_nan=False):
    """Append one JSONL record without implicitly creating a missing experiment."""
    with Path(path).open('a') as file:
        file.write(json.dumps(value, ensure_ascii=ensure_ascii, allow_nan=allow_nan) + '\n')


OUTPUT_DIR = REAL_DATA / "force"
SCHEMA_VERSION = 1
DEFAULT_GRAVITY = (0.0, 0.0, -9.80665)
RAW_FORCE = "force_data"
EXTERNAL_FORCE = "zero_force_data"
FORCE_FRAMES = {
    RAW_FORCE: "sensor",
    EXTERNAL_FORCE: "sensor",
    "work_zero_force_data": "controller_work",
    "tool_zero_force_data": "controller_tool",
}
WRENCH_ORDER_UNITS = ("Fx [N]", "Fy [N]", "Fz [N]", "Mx [N·m]", "My [N·m]", "Mz [N·m]")
MIN_SAMPLE_FRACTION = 0.75
MAX_JOINT_SPAN_DEG = 0.1
MIN_GRAVITY_SEPARATION_DEG = 10.0
MAX_DESIGN_CONDITION = 50.0


def finite_vector(values, size, label):
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} 需要 {size} 个有限数值")
    return result


class PayloadArm(RealManArm):
    """复用连接和实测 DH 法兰 FK，成对查询机械臂状态与六维力。"""

    def read_payload_sample(self):
        with self._lock:
            state = self.read_state()
            force_start = monotonic()
            force = self._connection.read("rm_get_force_data")
            force_end = monotonic()
        if not isinstance(force, dict):
            raise HardwareError("rm_get_force_data 回包格式无效")
        try:
            channels = {
                name: finite_vector(force.get(name), 6, name).tolist()
                for name in FORCE_FRAMES
                if name in force or name in (RAW_FORCE, EXTERNAL_FORCE)
            }
        except (TypeError, ValueError) as exc:
            raise HardwareError(f"rm_get_force_data · {exc}") from exc
        return {
            **channels,
            "force_timestamp_s": (force_start + force_end) / 2,
            "force_request_interval_s": [force_start, force_end],
            "arm_timestamp_s": state.timestamp_s,
            "arm_request_interval_s": [state.request_start_s, state.request_end_s],
            "joint_deg": state.joint_deg.tolist(),
            "controller_pose_m_rad": state.controller_pose_m_rad.tolist(),
            "T_base_flange": state.T_base_flange.tolist(),
            "arm_error_codes": state.error_codes,
        }


def capture_window(arm, duration, rate):
    samples = []
    read_errors = Counter()
    started = monotonic()
    deadline = started + duration
    next_poll = started
    while (now := monotonic()) < deadline:
        if now < next_poll:
            sleep(min(next_poll, deadline) - now)
            continue
        next_poll = now + 1 / rate
        try:
            sample = arm.read_payload_sample()
        except HardwareError as exc:
            read_errors[str(exc)] += 1
            continue
        samples.append(sample)
        if any(sample["arm_error_codes"]):
            break

    elapsed = monotonic() - started
    quality = {
        "duration_s": elapsed,
        "sample_count": len(samples),
        "actual_rate_hz": len(samples) / elapsed,
        "read_failures": sum(read_errors.values()),
        "read_errors": dict(read_errors),
    }
    span = None
    if samples:
        span = float(np.ptp([row["joint_deg"] for row in samples], axis=0).max())
        quality["max_state_force_skew_s"] = max(
            abs(row["arm_timestamp_s"] - row["force_timestamp_s"]) for row in samples
        )
    quality["max_joint_span_deg"] = span
    reason = None
    if samples and any(samples[-1]["arm_error_codes"]):
        reason = f"控制器错误码 {samples[-1]['arm_error_codes']}"
    elif len(samples) < max(3, ceil(MIN_SAMPLE_FRACTION * duration * rate)):
        reason = "有效配对样本不足，请检查通信或调低 --rate 后重新采集"
    elif span > MAX_JOINT_SPAN_DEG:
        reason = f"关节角变化 {span:.3f}°，请等待机械臂停稳"
    return samples, quality, reason


def session_geometry(session):
    rotation = np.asarray(session["R_flange_sensor"], dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError("R_flange_sensor 需要 3×3 旋转矩阵")
    origin = session["sensor_origin_flange_m"]
    if origin is not None:
        origin = finite_vector(origin, 3, "sensor_origin_flange_m")
    validate_transform(transform(np.zeros(3), rotation), "法兰到传感器的旋转")
    gravity = finite_vector(session["gravity_base_m_s2"], 3, "gravity_base_m_s2")
    magnitude = np.linalg.norm(gravity)
    if not isfinite(magnitude) or magnitude <= 0.0:
        raise ValueError("基座重力向量需要有限且非零的模长")
    return rotation, gravity, origin


def summarize_pose(samples, rotation, gravity):
    flanges = np.stack([validate_transform(row["T_base_flange"], "T_base_flange") for row in samples])
    gravity_sensor = (flanges[:, :3, :3] @ rotation).transpose(0, 2, 1) @ gravity
    raw = np.stack([finite_vector(row[RAW_FORCE], 6, RAW_FORCE) for row in samples])
    external = np.stack([finite_vector(row[EXTERNAL_FORCE], 6, EXTERNAL_FORCE) for row in samples])
    median = np.median(raw, axis=0)
    return {
        "gravity_sensor_m_s2": gravity_sensor.mean(axis=0).tolist(),
        "raw_median": median.tolist(),
        "compensated_median": np.median(external, axis=0).tolist(),
        "raw_mad": np.median(np.abs(raw - median), axis=0).tolist(),
    }


def nearest_gravity_angle(gravity, previous):
    if not previous:
        return None
    other = np.array([pose["gravity_sensor_m_s2"] for pose in previous])
    cosines = (other @ gravity) / (np.linalg.norm(other, axis=1) * np.linalg.norm(gravity))
    return float(np.rad2deg(np.arccos(np.clip(cosines.max(), -1.0, 1.0))))


def design_matrix(poses, gravity_magnitude):
    """把重力除以 g 的模长，使两组回归列的条件数具有可比性。"""
    gravity = np.array([pose["gravity_sensor_m_s2"] for pose in poses]) / gravity_magnitude
    matrix = np.zeros((len(poses), 6, 10))
    matrix[:, :3, 0] = gravity
    matrix[:, :3, 1:4] = np.eye(3)
    # 力矩的三列依次为 e_x × g、e_y × g、e_z × g。
    matrix[:, 3:, 4:7] = np.cross(np.eye(3), gravity[:, None, :]).transpose(0, 2, 1)
    matrix[:, 3:, 7:10] = np.eye(3)
    return matrix.reshape(-1, 10)


def check_coverage(matrix):
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    tolerance = max(matrix.shape) * np.finfo(float).eps * singular_values[0]
    rank = int(np.count_nonzero(singular_values > tolerance))
    condition = float(singular_values[0] / singular_values[-1]) if rank == 10 else None
    if condition is None or condition > MAX_DESIGN_CONDITION:
        detail = "" if condition is None else f"，条件数 {condition:.1f}"
        raise ValueError(f"辨识姿态的重力方向覆盖不足（秩 {rank}/10{detail}），请补采不同倾角的辨识姿态")
    return {"rank": rank, "condition_number": condition, "singular_values": singular_values.tolist()}


def new_session_dir(source):
    root = OUTPUT_DIR if source == "realman" else REAL_DATA.parent / "outputs" / "force"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path(mkdtemp(prefix=f"{source}-{stamp}-", dir=root))


def collect(args):
    target_counts = {"identification": args.poses, "validation": args.validation_poses}
    session = {
        "record_type": "session",
        "schema_version": SCHEMA_VERSION,
        "data_source": "realman",
        "robot_model": ROBOT_MODEL,
        "R_flange_sensor": euler_matrix(np.deg2rad(args.sensor_rpy_deg)).tolist(),
        "sensor_origin_flange_m": args.sensor_origin_flange_m,
        "gravity_base_m_s2": args.gravity_base,
        "target_counts": target_counts,
        "target_duration_s": args.duration,
        "target_rate_hz": args.rate,
        "quality_limits": {
            "min_sample_fraction": MIN_SAMPLE_FRACTION,
            "max_joint_span_deg": MAX_JOINT_SPAN_DEG,
            "min_gravity_separation_deg": MIN_GRAVITY_SEPARATION_DEG,
            "max_design_condition": MAX_DESIGN_CONDITION,
        },
        "force_channel_frames": FORCE_FRAMES,
        "wrench_order_units": WRENCH_ORDER_UNITS,
        "timestamp_convention": "host_monotonic_request_midpoint_s",
    }
    rotation, gravity, _ = session_geometry(session)
    with PayloadArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms) as arm:
        session["robot_identity"] = arm.identity
        session["controller_frames_at_start"] = arm.read_frames()
        session["clock_anchor"] = {"monotonic_s": monotonic(), "unix_time_ns": time_ns()}
        path = new_session_dir("realman") / "samples.jsonl"
        append_json(path, session, ensure_ascii=False)
        print(f"采集文件 {path}", flush=True)
        print("请通过示教器调整倾角，保持末端悬空且夹爪开度一致。", flush=True)
        accepted = []
        attempt = 0
        for role, target in target_counts.items():
            label = "辨识" if role == "identification" else "独立验证"
            group = []
            while True:
                try:
                    answer = input(f"{label}姿态 {len(group) + 1}（目标 {target}），停稳后按 Enter，q 退出　")
                except EOFError:
                    answer = "q"
                if answer.strip().lower() == "q":
                    print(f"采集提前结束，已完成的采集段保存在 {path}", file=sys.stderr)
                    return 1
                if answer.strip():
                    continue

                attempt += 1
                samples, quality, reason = capture_window(arm, args.duration, args.rate)
                if reason is None:
                    summary = summarize_pose(samples, rotation, gravity)
                    angle = nearest_gravity_angle(summary["gravity_sensor_m_s2"], accepted)
                    quality["nearest_gravity_angle_deg"] = angle
                    quality["gravity_sensor_m_s2"] = summary["gravity_sensor_m_s2"]
                    if angle is not None and angle < MIN_GRAVITY_SEPARATION_DEG:
                        reason = f"重力方向与已采姿态仅相差 {angle:.1f}°，请改变末端倾角"
                    else:
                        accepted.append(summary)
                        group.append(summary)
                append_json(
                    path,
                    {
                        "record_type": "pose",
                        "id": attempt,
                        "role": role,
                        "accepted": reason is None,
                        "rejection_reason": reason,
                        "quality": quality,
                        "samples": samples,
                    },
                    ensure_ascii=False,
                )
                outcome = f"需重采 · {reason}" if reason else f"已接收{label}姿态"
                print(
                    f"{outcome} · {quality['sample_count']} 个配对样本 · "
                    f"{quality['actual_rate_hz']:.1f} Hz · 读取失败 {quality['read_failures']} 次",
                    flush=True,
                )
                if len(group) < target:
                    continue
                if role == "identification":
                    try:
                        check_coverage(design_matrix(group, np.linalg.norm(gravity)))
                    except ValueError as exc:
                        print(str(exc), flush=True)
                        continue
                break
    print(f"采集完成 · {path}", flush=True)
    return 0


def read_session(path):
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {line_number} 行不是完整 JSON 记录") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path} 第 {line_number} 行需要 JSON 对象")
            records.append(record)
    if (
        not records
        or records[0].get("record_type") != "session"
        or records[0].get("schema_version") != SCHEMA_VERSION
        or records[0].get("data_source") not in ("realman", "synthetic")
    ):
        raise ValueError("缺少有效的采集会话头、版本或数据来源")
    session, *rows = records
    return session, rows


def pose_residuals(poses, predicted):
    measured = np.array([pose["raw_median"] for pose in poses])
    residual = measured - predicted
    return {
        "pose_count": len(poses),
        "force_rmse_n": float(np.sqrt(np.mean(residual[:, :3] ** 2))),
        "torque_rmse_nm": float(np.sqrt(np.mean(residual[:, 3:] ** 2))),
        "axis_rmse": np.sqrt(np.mean(residual**2, axis=0)).tolist(),
        "poses": [
            {**pose, "predicted_raw_wrench": expected.tolist(), "raw_wrench_residual": error.tolist()}
            for pose, expected, error in zip(poses, predicted, residual)
        ],
    }


def identify(session, rows, requested_sign):
    rotation, gravity, sensor_origin = session_geometry(session)
    gravity_magnitude = np.linalg.norm(gravity)
    groups = {"identification": [], "validation": []}
    accepted = []
    rejected = []
    seen = set()
    for row in rows:
        pose_id, role = row.get("id"), row.get("role")
        if (
            row.get("record_type") != "pose"
            or type(pose_id) is not int
            or pose_id in seen
            or role not in groups
            or type(row.get("accepted")) is not bool
        ):
            raise ValueError(f"无效或重复的姿态记录 {pose_id}")
        seen.add(pose_id)
        pose = {"id": pose_id, "role": role, "quality": row["quality"]}
        if not row["accepted"]:
            rejected.append({**pose, "reason": row["rejection_reason"]})
            continue
        if len(row["samples"]) < 3 or any(any(sample["arm_error_codes"]) for sample in row["samples"]):
            raise ValueError(f"姿态 {pose_id} 的有效样本不足或机械臂有错误码")
        pose.update(summarize_pose(row["samples"], rotation, gravity))
        angle = nearest_gravity_angle(pose["gravity_sensor_m_s2"], accepted)
        if angle is not None and angle < MIN_GRAVITY_SEPARATION_DEG:
            raise ValueError(f"姿态 {pose_id} 的重力方向与已有姿态仅相差 {angle:.1f}°")
        accepted.append(pose)
        groups[role].append(pose)

    fit_poses, validation_poses = groups["identification"], groups["validation"]
    min_identification = max(3, session["target_counts"]["identification"])
    min_validation = max(1, session["target_counts"]["validation"])
    if len(fit_poses) < min_identification or len(validation_poses) < min_validation:
        raise ValueError(
            f"有效姿态不足，辨识 {len(fit_poses)}/{min_identification}，"
            f"验证 {len(validation_poses)}/{min_validation}"
        )
    matrix = design_matrix(fit_poses, gravity_magnitude)
    coverage = check_coverage(matrix)
    observed = np.array([pose["raw_median"] for pose in fit_poses])
    params = np.linalg.lstsq(matrix, observed.ravel(), rcond=None)[0]
    predicted = (matrix @ params).reshape(-1, 6)
    signed_mass = float(params[0] / gravity_magnitude)
    force_variation = np.sum((observed[:, :3] - observed[:, :3].mean(axis=0)) ** 2)
    force_residual = np.sum((observed[:, :3] - predicted[:, :3]) ** 2)
    if abs(signed_mass) <= 1e-6 or force_residual >= 0.5 * force_variation:
        raise ValueError("原始力的重力分量无法与残差可靠区分，请检查通道、传感器坐标和静态采集记录")
    sign = (1 if signed_mass > 0 else -1) if requested_sign == "auto" else int(requested_sign)
    mass = sign * signed_mass
    if mass <= 0.0:
        raise ValueError("按指定力旋量符号求得的质量为负，请检查坐标和 --wrench-sign")
    first_moment = sign * params[4:7] / gravity_magnitude
    center = first_moment / mass
    center_flange = None if sensor_origin is None else (sensor_origin + rotation @ center).tolist()
    validation_prediction = (design_matrix(validation_poses, gravity_magnitude) @ params).reshape(-1, 6)
    return {
        "schema_version": SCHEMA_VERSION,
        "data_source": session["data_source"],
        "robot_model": session["robot_model"],
        "fitted_channel": RAW_FORCE,
        "wrench_sign": sign,
        "wrench_sign_request": requested_sign,
        "signed_raw_mass_kg": signed_mass,
        "wrench_order_units": session["wrench_order_units"],
        "gravity_base_m_s2": gravity.tolist(),
        "R_flange_sensor": rotation.tolist(),
        "sensor_origin_flange_m": None if sensor_origin is None else sensor_origin.tolist(),
        "mass_kg": mass,
        "first_moment_sensor_kg_m": first_moment.tolist(),
        "center_of_mass_sensor_m": center.tolist(),
        "center_of_mass_flange_m": center_flange,
        "raw_force_bias_sensor_n": params[1:4].tolist(),
        "raw_torque_bias_sensor_nm": params[7:10].tolist(),
        "identification": {
            **coverage,
            "force_r_squared": float(1 - force_residual / force_variation),
            **pose_residuals(fit_poses, predicted),
        },
        "validation": pose_residuals(validation_poses, validation_prediction),
        "rejected_poses": rejected,
    }


def fit(args):
    path = args.input.resolve()
    session, rows = read_session(path)
    result = identify(session, rows, args.wrench_sign)
    source = result["data_source"]
    if (
        path.name == "samples.jsonl"
        and path.parent.parent == OUTPUT_DIR.resolve()
        and path.parent.name.startswith(source + "-")
    ):
        folder = path.parent
    else:
        folder = new_session_dir(source)
    result_path = folder / "result.json"
    result["samples_file"] = str(path)
    with TemporaryDirectory(dir=folder) as staging:
        staged = Path(staging) / result_path.name
        write_json(staged, result, ensure_ascii=False)
        staged.replace(result_path)
    print(f"辨识结果 [{source}] · {result_path}", flush=True)
    print_json(
        {
            "mass_kg": result["mass_kg"],
            "center_of_mass_sensor_m": result["center_of_mass_sensor_m"],
            "wrench_sign": result["wrench_sign"],
            "validation_force_rmse_n": result["validation"]["force_rmse_n"],
            "validation_torque_rmse_nm": result["validation"]["torque_rmse_nm"],
        }
    )
    return 0


def synthetic_session(*, noisy=False, sign=1):
    rng = np.random.default_rng(2026)
    mass = 0.74
    center = np.array([0.025, -0.018, 0.103])
    bias = np.array([0.38, -0.21, 0.14, 0.020, -0.013, 0.034])
    rotation = euler_matrix([0.13, -0.27, 0.31])
    session = {
        "record_type": "session",
        "schema_version": SCHEMA_VERSION,
        "data_source": "synthetic",
        "robot_model": ROBOT_MODEL,
        "gravity_base_m_s2": DEFAULT_GRAVITY,
        "R_flange_sensor": rotation.tolist(),
        "sensor_origin_flange_m": [0.001, -0.002, -0.01],
        "target_counts": {"identification": 6, "validation": 2},
        "wrench_order_units": WRENCH_ORDER_UNITS,
    }
    rpy_list = [
        (0.0, 0.0, 0.0),
        (np.pi, 0.0, 0.0),
        (np.pi / 2, 0.0, 0.0),
        (-np.pi / 2, 0.0, 0.0),
        (0.0, np.pi / 2, 0.0),
        (0.0, -np.pi / 2, 0.0),
        (0.62, 0.74, 0.35),
        (-0.82, -0.48, -1.2),
    ]
    rows = []
    for pose_id, rpy in enumerate(rpy_list, 1):
        base_sensor = euler_matrix(rpy)
        base_flange = transform([0.3, 0.0, 0.43], base_sensor @ rotation.T).tolist()
        weight = mass * (base_sensor.T @ DEFAULT_GRAVITY)
        wrench = np.tile(bias + sign * np.r_[weight, np.cross(center, weight)], (100, 1))
        if noisy:
            wrench += rng.normal(scale=[0.10] * 3 + [0.004] * 3, size=wrench.shape)
            wrench[::19] += [15.0, -12.0, 17.0, 0.5, -0.4, 0.6]
        rows.append(
            {
                "record_type": "pose",
                "id": pose_id,
                "role": "identification" if pose_id <= 6 else "validation",
                "accepted": True,
                "quality": {"sample_count": 100},
                "samples": [
                    {
                        RAW_FORCE: value.tolist(),
                        EXTERNAL_FORCE: [0.0] * 6,
                        "T_base_flange": base_flange,
                        "arm_error_codes": [],
                    }
                    for value in wrench
                ],
            }
        )
    return session, rows, mass, center, bias


def self_test():
    reports = {}
    for name, noisy, sign, mass_tol, center_tol in (
        ("exact", False, 1, 1e-12, 1e-12),
        ("noise_and_outliers", True, -1, 0.010, 0.002),
    ):
        session, rows, mass, center, bias = synthetic_session(noisy=noisy, sign=sign)
        result = identify(session, rows, "auto")
        mass_error = abs(result["mass_kg"] - mass)
        center_error = float(np.linalg.norm(result["center_of_mass_sensor_m"] - center))
        estimated_bias = np.r_[result["raw_force_bias_sensor_n"], result["raw_torque_bias_sensor_nm"]]
        np.testing.assert_allclose(estimated_bias[:3], bias[:3], atol=mass_tol * 10, rtol=0)
        np.testing.assert_allclose(estimated_bias[3:], bias[3:], atol=center_tol * 10, rtol=0)
        if mass_error > mass_tol or center_error > center_tol or result["wrench_sign"] != sign:
            raise ValueError(f"合成数据参数恢复失败 · {name}")
        reports[name] = {
            "mass_error_kg": mass_error,
            "center_error_m": center_error,
            "validation_force_rmse_n": result["validation"]["force_rmse_n"],
            "validation_torque_rmse_nm": result["validation"]["torque_rmse_nm"],
        }

    for sample in rows[-1]["samples"]:
        sample[RAW_FORCE][0] += 5.0
    changed_validation = identify(session, rows, "auto")
    np.testing.assert_equal(changed_validation["mass_kg"], result["mass_kg"])
    np.testing.assert_equal(changed_validation["center_of_mass_sensor_m"], result["center_of_mass_sensor_m"])
    np.testing.assert_equal(changed_validation["identification"], result["identification"])
    if changed_validation["validation"]["force_rmse_n"] <= 1.0:
        raise ValueError("合成数据独立验证未检出验证姿态的扰动")
    same_direction = [{"gravity_sensor_m_s2": DEFAULT_GRAVITY}] * 6
    try:
        check_coverage(design_matrix(same_direction, np.linalg.norm(DEFAULT_GRAVITY)))
    except ValueError:
        reports["degenerate_coverage_rejected"] = True
    else:
        raise ValueError("合成数据退化姿态检查失败")
    report = {"data_source": "synthetic", "passed": True, "validation_independence_verified": True, **reports}
    path = new_session_dir("synthetic") / "self_test.json"
    write_json(path, report, ensure_ascii=False)
    print(f"合成数据测试 · {path}", flush=True)
    print_json(report)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect", help="用示教器手动调整姿态后进行只读采集")
    add_arm_arguments(capture, required=True)
    capture.add_argument("--poses", type=int, default=6, help="辨识姿态数（默认 6，最少 3）")
    capture.add_argument("--validation-poses", type=int, default=2, help="独立验证姿态数（默认 2，最少 1）")
    capture.add_argument("--duration", type=float, default=5.0, help="每个姿态的采集时长（秒，默认 5）")
    capture.add_argument("--rate", type=float, default=20.0, help="配对查询的目标频率（Hz，默认 20）")
    capture.add_argument(
        "--gravity-base",
        type=float,
        nargs=3,
        metavar=("GX", "GY", "GZ"),
        default=DEFAULT_GRAVITY,
        help="基座系重力向量（m/s²，默认 0 0 -9.80665）",
    )
    capture.add_argument(
        "--sensor-rpy-deg",
        type=float,
        nargs=3,
        metavar=("R", "P", "Y"),
        default=(0.0, 0.0, 0.0),
        help="传感器相对法兰的固定轴 XYZ 旋转（度，默认轴向对齐）",
    )
    capture.add_argument(
        "--sensor-origin-flange-m",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="传感器测量原点在法兰系的位置（m），用于额外输出法兰系重心",
    )
    solve = commands.add_parser("fit", help="从采集文件离线拟合并计算独立姿态残差")
    solve.add_argument("--input", type=Path, required=True, help="采集会话的 samples.jsonl")
    solve.add_argument(
        "--wrench-sign",
        choices=("auto", "1", "-1"),
        default="auto",
        help="原始力旋量相对重力模型的公共符号（默认由辨识姿态的力斜率确定）",
    )
    commands.add_parser("self-test", help="用带真值的合成数据验证参数恢复和独立验证")
    args = parser.parse_args(argv)

    try:
        if args.command == "collect":
            if args.poses < 3 or args.validation_poses < 1:
                capture.error("--poses 至少为 3，--validation-poses 至少为 1")
            expected = args.duration * args.rate
            if args.duration <= 0 or args.rate <= 0 or not isfinite(expected) or expected < 3:
                capture.error("--duration 和 --rate 需要为有限正数，乘积至少为 3")
            return collect(args)
        if args.command == "fit":
            return fit(args)
        return self_test()
    except KeyboardInterrupt:
        print("已中断，已写入的采集段保留在会话文件中。", file=sys.stderr)
        return 130
    except (HardwareError, ValueError, OSError, KeyError, TypeError, np.linalg.LinAlgError, AssertionError) as exc:
        print(f"负载辨识 · {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
