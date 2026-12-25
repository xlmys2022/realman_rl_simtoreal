"""只读查询控制器、夹爪、相机或臂爪通信。不启用运动。"""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
from itertools import count
from math import isfinite
from time import monotonic, sleep

import numpy as np

from realman_rl_simtoreal import REALMAN_TABLETOP, REAL_DATA
from realman_rl_simtoreal.hardware import HardwareError
from realman_rl_simtoreal.hardware.arm import RealManArm, add_arm_arguments
from realman_rl_simtoreal.hardware.camera import RealSenseCamera
from realman_rl_simtoreal.hardware.gripper import RealManGripper
from realman_rl_simtoreal.hardware.servo import latency_distribution
from realman_rl_simtoreal.vision import RealCubeLocalizer, load_calibration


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


def collect_communication_telemetry(arm, gripper, *, cycles=120, period_s=0.05, clock=monotonic, wait=sleep):
    """按策略周期测量查询时延和覆盖率。传入的两个设备只调用读接口。"""
    if type(cycles) is not int or cycles < 1:
        raise ValueError("采样周期数必须为正整数")
    if not np.isfinite(period_s) or period_s <= 0:
        raise ValueError("诊断采样周期须为有限正数（s）")
    before = _controller_snapshot(arm, clock)
    origin = clock()
    rows = []
    joint_origin = None
    peak_joint_drift = 0.0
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
            peak_joint_drift = max(peak_joint_drift, float(np.max(np.abs(arm_state.joint_deg - joint_origin))))
        paired = arm_state is not None and jaw_state is not None
        healthy = paired and not any(arm_state.error_codes) and jaw_ready
        overrun = ended > deadline
        # SDK 时间为主机查询中点，不能当作控制器采样时钟。保留两段窗口和最坏跨距。
        rows.append(
            dict(
                row,
                status="sampled",
                started_s=started,
                finished_s=ended,
                start_lateness_s=started - release,
                elapsed_s=ended - started,
                overrun=overrun,
                arm=_arm_record(arm_state, arm_window, arm_error),
                gripper=jaw,
                paired=paired,
                midpoint_skew_s=abs(jaw_state.timestamp_s - arm_state.timestamp_s) if paired else None,
                pair_window_s=jaw_window[1] - arm_window[0] if paired else None,
                healthy=healthy,
                healthy_on_time=healthy and not overrun,
            )
        )
    after = _controller_snapshot(arm, clock)
    sampled = [row for row in rows if row["status"] == "sampled"]
    pairs = [row for row in sampled if row["paired"]]
    usable = sum(row["healthy_on_time"] for row in sampled)
    frames = before["frames"] or {}
    guards_reported = (
        not (before["errors"] or after["errors"])
        and before == after
        and frames.get("work", {}).get("name") == "Base"
        and frames.get("tool", {}).get("name") == REALMAN_TABLETOP.tcp_name
        and before["collision_stage"] > 0
    )
    return dict(
        schema=1,
        scope="read_only_host_polling",
        clock="host_monotonic",
        identity=arm.identity,
        control_period_s=period_s,
        controller_before=before,
        controller_after=after,
        cycles=rows,
        summary=dict(
            requested_cycles=cycles,
            sampled_cycles=len(sampled),
            skipped_cycles=cycles - len(sampled),
            overrun_cycles=sum(row["overrun"] for row in sampled),
            paired_cycles=len(pairs),
            healthy_pairs=sum(row["healthy"] for row in pairs),
            healthy_on_time_cycles=usable,
            healthy_on_time_coverage=usable / cycles,
            controller_guards_reported=bool(guards_reported),
            peak_joint_drift_deg=peak_joint_drift if joint_origin is not None else None,
            cycle_latency=latency_distribution([row["elapsed_s"] for row in sampled]),
            pair_window=latency_distribution([row["pair_window_s"] for row in pairs]),
            midpoint_skew=latency_distribution([row["midpoint_skew_s"] for row in pairs]),
            read_only_check_passed=usable == cycles and bool(guards_reported),
        ),
    )


class RealRgbdPreview:
    def __init__(self, *, localization, depth_max_m):
        import cv2
        import tkinter as tk

        self._cv2 = cv2
        self._tk = tk
        self.depth_max_m = depth_max_m
        try:
            self.window = tk.Tk()
        except tk.TclError as exc:
            raise RuntimeError(f"无法打开显示窗口，可用 --no-preview · {exc}") from exc
        self.window.title("RealSense 方块定位" if localization else "RealSense RGB-D 检查")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", self.close)
        self.window.bind("<Key-q>", self.close)
        self.open = True
        self._images = []
        names = ("RGB", "深度（m）", "HSV Mask · 最大连通域") if localization else ("RGB", "深度（m）")
        for column, name in enumerate(names):
            tk.Label(self.window, text=name).grid(row=0, column=column, padx=4)
            image = tk.Label(self.window)
            image.grid(row=1, column=column, padx=4)
            self._images.append(image)
        self._status = tk.Label(self.window, anchor="w", justify="left")
        self._status.grid(row=2, column=0, columnspan=len(names), padx=8, pady=6, sticky="ew")

    def render(self, sample, status, *, mask=None, centroid=None):
        cv2 = self._cv2
        bgr = cv2.cvtColor(sample.rgb, cv2.COLOR_RGB2BGR)
        if centroid is not None:
            cv2.circle(bgr, tuple(round(x) for x in centroid), 6, (255, 255, 255), 2)
        valid = np.isfinite(sample.depth_m) & (sample.depth_m > 0)
        depth = np.where(valid, sample.depth_m, 0)
        level = (255 * (1 - np.clip(depth / self.depth_max_m, 0, 1))).astype(np.uint8)
        color_depth = cv2.applyColorMap(level, cv2.COLORMAP_TURBO)
        color_depth[~valid] = 0
        panels = (bgr, color_depth) if mask is None else (bgr, color_depth, mask)
        height, width = depth.shape
        scale = min(
            1.0,
            0.90 * self.window.winfo_screenwidth() / (width * len(panels)),
            0.75 * self.window.winfo_screenheight() / height,
        )
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        for label, image in zip(self._images, panels):
            if size != (width, height):
                resampling = cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_AREA
                image = cv2.resize(image, size, interpolation=resampling)
            _, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
            photo = self._tk.PhotoImage(master=self.window, data=png.tobytes(), format="png")
            label.configure(image=photo)
            label.photo = photo
        self._status.configure(text=status)
        self.window.update()

    def close(self, _event=None):
        if self.open:
            self.open = False
            self.window.destroy()


def add_camera_arguments(parser):
    parser.add_argument("--serial", help="RealSense 序列号。多台设备时选择其中一台")
    parser.add_argument("--width", type=int, default=640, help="RGB 和深度流宽度（像素）")
    parser.add_argument("--height", type=int, default=480, help="RGB 和深度流高度（像素）")
    parser.add_argument("--fps", type=int, default=30, help="RGB 和深度流帧率")
    parser.add_argument("--camera-timeout-ms", type=int, default=2000, help="配对帧等待超时（ms）")
    parser.add_argument("--frames", type=int, default=0, help="采集帧数。0 表示持续运行")
    parser.add_argument("--no-preview", action="store_true", help="输出逐帧 JSONL，适用于无桌面会话")
    parser.add_argument("--depth-max-m", type=float, default=1.5, help="深度预览色条的上限（m）")


def camera_from_args(args, *, calibrated_serial=None):
    if args.frames < 0:
        raise ValueError("--frames 必须为非负整数")
    if not isfinite(args.depth_max_m) or args.depth_max_m <= 0:
        raise ValueError("--depth-max-m 必须为有限正数")
    if calibrated_serial is not None and args.serial not in (None, calibrated_serial):
        raise ValueError("--serial 与真机标定中的 camera_serial 不一致")
    return RealSenseCamera(
        serial=calibrated_serial or args.serial,
        width=args.width,
        height=args.height,
        fps=args.fps,
        timeout_ms=args.camera_timeout_ms,
    )


def print_json(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def run_rgbd_view(args, camera, *, localizer=None, arm=None):
    preview = None
    print_json({"camera": camera.info})
    try:
        if not args.no_preview:
            try:
                preview = RealRgbdPreview(localization=localizer is not None, depth_max_m=args.depth_max_m)
            except (ImportError, OSError) as exc:
                raise RuntimeError("预览需要 Tkinter，终端采集可使用 --no-preview") from exc
        for index in count(1):
            observation = localizer.capture(camera, arm) if localizer is not None else None
            sample = observation.sample if observation is not None else camera.capture()
            valid = sample.depth_m[np.isfinite(sample.depth_m) & (sample.depth_m > 0)]
            fraction = valid.size / sample.depth_m.size
            data = {
                "frame": index,
                "timing": asdict(sample.timing),
                "valid_depth_fraction": fraction,
                "median_depth_m": float(np.median(valid)) if valid.size else None,
            }
            status = f"帧 {index}    有效深度 {fraction:.1%}" f"    预览范围 0–{args.depth_max_m:g} m"
            mask, centroid = None, None
            if observation is not None:
                tracking, mask = observation.tracking, observation.mask
                data.update(
                    cube_center_base_m=None,
                    confidence=0.0,
                    T_base_color=observation.T_base_color.tolist(),
                    arm_timestamps_s=observation.arm_timestamps_s,
                    cube_center_color_m=None,
                    cube_edge_direction_deg=None,
                )
                if observation.T_base_flange is not None:
                    data.update(
                        T_base_flange=observation.T_base_flange.tolist(),
                        T_base_tcp=observation.T_base_tcp.tolist(),
                        controller_pose_m_rad=observation.controller_pose_m_rad.tolist(),
                    )
                if tracking is None:
                    status += "\n未检出有效方块"
                else:
                    coordinates = tracking["position_m"].tolist()
                    centroid = tracking["centroid_px"]
                    confidence = tracking["confidence"]
                    data.update(cube_center_base_m=coordinates, confidence=confidence)
                    T = observation.T_base_color
                    data['cube_center_color_m'] = (T[:3, :3].T @ (coordinates - T[:3, 3])).tolist()
                    x, y, z = coordinates
                    status += (
                        f"\n基座系方块中心  X {x:+.4f}   Y {y:+.4f}   Z {z:+.4f} m" f"    置信度 {confidence:.2f}"
                    )
                    if observation.yaw_rad is not None:
                        direction = float(np.rad2deg(observation.yaw_rad) % 90.0)
                        data["cube_edge_direction_deg"] = direction
                        status += f"    边方向 {direction:.1f}°（模 90°）"
            if preview is None:
                print_json(data)
            else:
                preview.render(sample, status, mask=mask, centroid=centroid)
                if not preview.open:
                    break
            if args.frames and index >= args.frames:
                break
    finally:
        if preview is not None:
            preview.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    cam = modes.add_parser('camera', help='显示 RGB-D，--locate 同步腕部位姿')
    add_camera_arguments(cam)
    add_arm_arguments(cam, required=False)
    cam.add_argument('--locate', action='store_true')
    for name in ('arm', 'gripper', 'communication'):
        command = modes.add_parser(name)
        add_arm_arguments(command, required=True)
    command.add_argument('--cycles', type=int, default=120)
    args = parser.parse_args()
    with ExitStack() as stack:
        arm = None
        if args.mode != 'camera' or args.locate:
            if not args.ip:
                parser.error('同步腕部定位需要 --ip')
            arm = stack.enter_context(RealManArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms))
        if args.mode == 'camera':
            calibration = load_calibration() if args.locate else None
            camera = stack.enter_context(
                camera_from_args(args, calibrated_serial=calibration.camera_serial if calibration else None)
            )
            if args.locate:
                camera.capture()
            run_rgbd_view(args, camera, localizer=RealCubeLocalizer(calibration) if calibration else None, arm=arm)
        elif args.mode == 'communication':
            report = collect_communication_telemetry(arm, RealManGripper(arm), cycles=args.cycles)
            path = REAL_DATA / 'communication' / datetime.now().strftime('%Y%m%d_%H%M%S_%f.json')
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('x') as file:
                json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
            print_json(dict(file=str(path), **report['summary']))
            return int(not report['summary']['read_only_check_passed'])
        elif args.mode == 'gripper':
            state = RealManGripper(arm).read_state()
            print_json(asdict(state))
            return int(not state.online or not state.enabled or state.error)
        else:
            state = arm.read_state()
            stage = arm.read_collision_stage()
            print_json(
                dict(
                    identity=arm.identity,
                    frames=arm.read_frames(),
                    joint_deg=state.joint_deg.tolist(),
                    pose=state.controller_pose_m_rad.tolist(),
                    T_base_flange=state.T_base_flange.tolist(),
                    error_codes=state.error_codes,
                    kinematics=arm.read_kinematic_parameters(),
                    collision_stage=stage,
                    max_line_speed_m_s=arm.read_max_line_speed(),
                    tool_voltage_v=arm.read_tool_voltage(),
                )
            )
            return int(any(state.error_codes) or stage <= 0)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
