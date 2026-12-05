"""RML63II-6FB 状态、经确认的 MoveJ/MoveL 和故障止停。"""

from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic, sleep

import numpy as np

from ..robot.state import ArmState
from ..paths import ROBOT_MODEL
from ..robot.geometry import euler_matrix, modified_dh_transform, transform
from . import HardwareError, HardwareTimeout
from .sdk import RealManConnection
from ..robot.realman_config import REALMAN_HARDWARE, REALMAN_TABLETOP
from .safety import MotionLimits, MotionSafetyError, MotionSpeedMonitor


@dataclass(frozen=True)
class MotionSnapshot:
    state: ArmState
    tcp: np.ndarray
    rotation: np.ndarray
    controller_tool: np.ndarray
    joint_low: np.ndarray
    joint_high: np.ndarray
    collision_stage: int


def _six(values, label):
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise HardwareError(f"{label} 需要六个有限数值") from exc
    if array.shape != (6,) or not np.isfinite(array).all():
        raise HardwareError(f"{label} 需要六个有限数值")
    return array


class RealManArm:
    """with 块管理连接。动作须显式启用、提供现场限值并逐条人工确认。"""

    def __init__(self, ip, *, port=8080, timeout_ms=500, enable_motion=False, limits=None, confirm=None, monitor=None):
        self._connection = RealManConnection(ip, port, timeout_ms, monitor=monitor)
        if enable_motion is True and not isinstance(limits, MotionLimits):
            raise ValueError("启用运动需要显式提供现场 MotionLimits")
        self.ip = self._connection.ip
        self.port = self._connection.port
        self.timeout_ms = self._connection.timeout_ms
        self._motion_enabled = enable_motion is True
        self._limits = limits
        self._confirm = confirm
        self._lock = self._connection.lock
        self._faulted = False
        self._mdh = None
        self.identity = None

    def __enter__(self):
        with self._lock:
            self._connection.open()
            try:
                self.identity = self._read_identity()
                self._require_real_mode()
                dh = self._connection.read("rm_get_DH_data")
                if not isinstance(dh, dict):
                    raise HardwareError("控制器 DH 回包格式无效")
                # 活动工具系可变，法兰 FK 使用本次连接从控制器读回的 DH。
                self._mdh = np.column_stack([
                    _six(dh.get("a"), "控制器 DH a"), _six(dh.get("d"), "控制器 DH d"),
                    np.deg2rad(_six(dh.get("alpha"), "控制器 DH alpha")),
                    np.deg2rad(_six(dh.get("offset"), "控制器 DH offset")),
                ])
            except BaseException as exc:
                self.__exit__(type(exc), exc, exc.__traceback__)
                raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.close()
        except Exception as close_error:
            if exc is None:
                raise
            exc.add_note(str(close_error))

    def close(self):
        self._connection.close()

    def _read_identity(self):
        # SDK 的字符串 RML_63 合并了多代型号，需核对原始枚举。
        identity, expected_force = self._connection.read_identity()
        expected = REALMAN_HARDWARE
        if (identity["arm_model_value"] != expected.sdk_arm_model_value
                or identity["force_type_value"] != expected_force
                or identity["arm_dof"] != expected.arm_dof
                or identity["controller_generation"] != expected.controller_generation):
            raise HardwareError(f"控制器与项目已核实的 {ROBOT_MODEL} 构型不匹配 · {identity}")
        return {"model": ROBOT_MODEL, **identity}

    def _require_real_mode(self):
        if self._connection.read("rm_get_arm_run_mode") != 1:
            raise HardwareError("控制器未处于真实模式，请在示教器检查当前模式")

    @contextmanager
    def motion_limits(self, limits):
        """在同一连接上切换当前执行阶段的工作空间和速度约束。"""
        if not isinstance(limits, MotionLimits):
            raise ValueError("运动阶段需要 MotionLimits")
        with self._lock:
            previous, self._limits = self._limits, limits
            try:
                yield
            finally:
                self._limits = previous

    def read_frames(self):
        """读取控制器当前工作系和工具系配置，保留 SDK 的 m/rad 表示。"""
        with self._lock:
            return {
                "work": self._connection.read("rm_get_current_work_frame"),
                "tool": self._connection.read("rm_get_current_tool_frame"),
            }

    def read_tool_voltage(self):
        """读取控制器配置的末端输出电压（V），供夹爪离线排查。"""
        with self._lock:
            code = self._connection.read("rm_get_tool_voltage")
        voltage_by_code = {0: 0, 1: 5, 2: 12, 3: 24}
        if type(code) is not int or code not in voltage_by_code:
            raise HardwareError(f"控制器末端供电枚举无效 · {code}")
        return voltage_by_code[code]

    def read_kinematic_parameters(self):
        """只读查询 DH、方向定义所用的关节限位和控制器速度配置。"""
        with self._lock:
            return dict(dh=self._connection.read("rm_get_DH_data"),
                        joint_min_deg=self._connection.read("rm_get_joint_min_pos"),
                        joint_max_deg=self._connection.read("rm_get_joint_max_pos"),
                        joint_max_speed_deg_s=self._connection.read("rm_get_joint_max_speed"))

    def read_state(self):
        with self._lock:
            began = monotonic()
            raw = self._connection.read("rm_get_current_arm_state")
            ended = monotonic()
            if not isinstance(raw, dict):
                raise HardwareError("控制器当前状态回包格式无效")
            joint = _six(raw.get("joint"), "控制器关节角")
            pose = _six(raw.get("pose"), "控制器末端位姿")
            try:
                codes = raw["err"]["err"]
                if not isinstance(codes, (list, tuple)) or any(type(c) not in (int, str) for c in codes):
                    raise ValueError("err")
                errors = tuple(int(code) for code in codes)
                if len(errors) != raw["err"]["err_len"]:
                    raise ValueError("err_len")
            except (KeyError, TypeError, ValueError) as exc:
                raise HardwareError("当前状态回包缺少有效的机械臂错误码") from exc
            flange = np.eye(4)
            for (a, d, alpha, offset), angle in zip(self._mdh, np.deg2rad(joint)):
                flange = flange @ modified_dh_transform(a, d, alpha, offset + angle)
            return ArmState(joint, pose, flange, errors, began, ended)

    def read_trajectory(self):
        """读回控制器轨迹类型枚举。0 表示无活动轨迹。"""
        return self._connection.read_trajectory()

    def require_motion_enabled(self):
        if not self._motion_enabled or self._faulted:
            raise MotionSafetyError("运动已禁用或当前连接已因运动异常锁定")

    def _confirm_motion(self, action, details):
        if not callable(self._confirm) or self._confirm(action, details) is not True:
            raise MotionSafetyError(f"未获人工确认 · {action}")

    def _controller_tool(self):
        frames = self.read_frames()
        work, tool = frames["work"], frames["tool"]
        work_pose = _six(work.get("pose"), "活动工作系")
        if work.get("name") != "Base" or not np.allclose(work_pose, 0, atol=1e-6, rtol=0):
            raise MotionSafetyError("直线及夹爪调试要求控制器工作系为 Base")
        active = _six(tool.get("pose"), "活动工具系")
        T_flange_active = transform(active[:3], euler_matrix(active[3:]))
        if tool.get("name") == "Arm_Tip" and np.allclose(T_flange_active, np.eye(4), atol=1e-6, rtol=0):
            return T_flange_active
        if (tool.get("name") == REALMAN_TABLETOP.tcp_name
                and np.allclose(T_flange_active, self._limits.T_flange_tcp, atol=1e-6, rtol=0)):
            return T_flange_active
        raise MotionSafetyError("活动工具系必须为法兰 Arm_Tip 或与实测 TCP 一致的 Grip_plus")

    def read_collision_stage(self):
        """只读查询控制器的动力学碰撞等级，0 表示关闭。"""
        with self._lock:
            stage = self._connection.read("rm_get_collision_stage")
            if type(stage) is not int or not 0 <= stage <= 8:
                raise HardwareError("控制器碰撞防护等级回包无效")
            return stage

    def read_max_line_speed(self):
        """控制器末端线速度上限，单位 m/s。"""
        with self._lock:
            return self._connection.read("rm_get_arm_max_line_speed")

    def read_joint_bounds(self):
        """当前控制器的关节限位，单位度。"""
        with self._lock:
            low = _six(self._connection.read("rm_get_joint_min_pos"), "控制器关节下限")
            high = _six(self._connection.read("rm_get_joint_max_pos"), "控制器关节上限")
            if np.any(low >= high):
                raise MotionSafetyError("控制器关节限位无效")
            return low, high

    def _require_collision_protection(self):
        stage = self.read_collision_stage()
        if stage == 0:
            raise MotionSafetyError("控制器的动力学碰撞防护关闭")
        return stage

    def _check_motion_state(self, state, joint_low, joint_high, controller_tool, *, check_workspace=True):
        if any(state.error_codes):
            raise MotionSafetyError(f"机械臂报错 · {state.error_codes}")
        if np.any(state.joint_deg < joint_low) or np.any(state.joint_deg > joint_high):
            raise MotionSafetyError("实测关节角超出控制器关节限位")
        pose = state.controller_pose_m_rad
        rotation = euler_matrix(pose[3:])
        # 先用当前工具系核对控制器回包，再从法兰 FK 计算真正要控制的 Grip_plus TCP。
        expected = state.T_base_flange @ controller_tool
        if (np.linalg.norm(pose[:3] - expected[:3, 3]) > 0.001
                or not np.allclose(rotation, expected[:3, :3], atol=0.005, rtol=0)):
            raise MotionSafetyError("控制器活动工具位姿与实时基座系 FK 不一致，请检查坐标系")
        tcp = state.T_base_flange @ self._limits.T_flange_tcp
        if check_workspace:
            self._limits.require_in_workspace(tcp[:3, 3], "实测 TCP")
        return tcp[:3, 3], tcp[:3, :3]

    def motion_snapshot(self, *, check_workspace=True):
        """只读取得停稳机械臂、控制器限位、活动工具系及碰撞防护等级。"""
        with self._lock:
            if not isinstance(self._limits, MotionLimits):
                raise MotionSafetyError("检查运动条件需要现场 MotionLimits")
            self._require_real_mode()
            tool = self._controller_tool()
            collision_stage = self._require_collision_protection()
            low, high = self.read_joint_bounds()
            if self.read_trajectory() != 0:  # RM_NO_PLANNING_E
                raise MotionSafetyError("控制器已有活动轨迹")
            state = self.read_state()
            tcp, rotation = self._check_motion_state(state, low, high, tool, check_workspace=check_workspace)
            return MotionSnapshot(state, tcp, rotation, tool, low, high, collision_stage)

    def check_motion_ready(self):
        """读取并核对有待人工确认的运动条件，不向控制器发送动作。"""
        with self._lock:
            return self.motion_snapshot().state

    @staticmethod
    def require_same_start(preview, live, *, position_tolerance_m=0.001):
        if (not np.allclose(preview.controller_tool, live.controller_tool, atol=1e-6, rtol=0)
                or np.max(np.abs(preview.state.joint_deg - live.state.joint_deg)) > 0.05
                or np.linalg.norm(preview.tcp - live.tcp) > position_tolerance_m):
            raise MotionSafetyError("人工确认期间关节、TCP 或活动工具系变化，请重新规划")

    def _send_linear_pose(self, pose, speed_pct):
        # 一条独立、无交融、非阻塞的直线。调用方负责确认、路径和反馈检查。
        with self._lock:
            self.require_motion_enabled()
            self._connection.command("rm_movel", pose.tolist(), speed_pct, 0, 0, 0)

    def stop_motion(self):
        """请求停止当前轨迹，并锁定本会话的后续运动。"""
        with self._lock:
            if not self._motion_enabled or not self._connection.connected:
                raise MotionSafetyError("轨迹停止需要已启用运动的连接")
            self._faulted = True
            self._connection.command("rm_set_arm_stop")

    def _stop_after_motion_error(self, error):
        try:
            self.stop_motion()
        except Exception as stop_error:
            raise MotionSafetyError(
                f"运动异常且控制器未确认轨迹停止，请使用现场急停 · {error} · {stop_error}"
            ) from error

    def move_joints(self, target_deg, *, speed_pct, action, preflight, interlock):
        """经确认执行一条经过预检的关节直线。"""
        return self.move_joint_path([target_deg], speed_pct=speed_pct, action=action,
                                    preflight=preflight, interlock=interlock)

    def move_joint_path(self, waypoints_deg, *, speed_pct, action, preflight, interlock, record=None):
        """一次确认分段路径，每段从实测停点重新核验，并等待到位。"""
        with self._lock:
            self.require_motion_enabled()
            targets = [_six(point, "关节运动目标") for point in waypoints_deg]
            if not targets:
                raise MotionSafetyError("关节路径至少需要一个目标")
            limits = self._limits
            if type(speed_pct) is not int or not 1 <= speed_pct <= limits.max_speed_pct:
                raise MotionSafetyError("关节运动速度百分比超出现场限值")
            preview = self.motion_snapshot()
            if any(np.any((target < preview.joint_low) | (target > preview.joint_high)) for target in targets):
                raise MotionSafetyError("关节运动目标超出控制器关节限位")
            preflight(preview, targets[0])
            self._confirm_motion(action, dict(start_joint_deg=preview.state.joint_deg.tolist(),
                                              target_joint_deg=targets[-1].tolist(),
                                              waypoints_joint_deg=[target.tolist() for target in targets],
                                              sdk_commands=[{'name': 'rm_movej', 'args': [point.tolist(), speed_pct, 0, 0, 0]}
                                                            for point in targets],
                                              speed_pct=speed_pct, tcp_workspace_min_m=limits.workspace_min_m,
                                              tcp_workspace_max_m=limits.workspace_max_m,
                                              max_tcp_speed_m_s=limits.max_linear_speed_m_s))
            start = self.motion_snapshot()
            self.require_same_start(preview, start)
            controller_speed = _six(self._connection.read("rm_get_joint_max_speed"), "控制器关节速度上限")
            if np.any(controller_speed <= 0):
                raise MotionSafetyError("控制器关节速度上限无效")
            nominal_speed = controller_speed * (speed_pct / 100)
            # 低速 MoveJ 的控制器插补和采样刷新可略超百分比换算值。
            joint_speed = np.minimum(controller_speed, nominal_speed + np.minimum(.5, nominal_speed * .15))
            for index, target in enumerate(targets):
                if index:
                    start = self.motion_snapshot()
                    if np.max(abs(start.state.joint_deg - targets[index - 1])) > .05:
                        raise MotionSafetyError("上一关节段停点发生变化")
                if (preview.collision_stage != start.collision_stage
                        or not np.array_equal(preview.controller_tool, start.controller_tool)):
                    raise MotionSafetyError("关节路径运行期间碰撞等级或工具坐标系变化")
                if np.any((target < start.joint_low) | (target > start.joint_high)):
                    raise MotionSafetyError("关节运动目标超出控制器关节限位")
                preflight(start, target)
                interlock()
                state = self._follow_joint_segment(start, target, speed_pct, joint_speed, interlock,
                                                   record=record, index=index)
            return state

    def _follow_joint_segment(self, start, target, speed_pct, joint_speed, interlock, *, record, index):
        limits = self._limits
        origin = start.state.joint_deg
        delta = target - origin
        if np.max(abs(delta)) <= .05:
            return start.state
        length_squared = float(delta @ delta)
        deadline = monotonic() + limits.completion_timeout_s
        speed_monitor = MotionSpeedMonitor(limits.max_linear_speed_m_s, joint_speed)
        speed_monitor.observe(start.state, start.tcp)
        try:
            sent_at = monotonic()
            if record is not None:
                record("traditional_arm_command", segment=index, target_joint_deg=target.tolist())
            self._connection.command("rm_movej", target.tolist(), speed_pct, 0, 0, 0)
            if record is not None:
                record("arm_ack", segment=index, latency_s=monotonic() - sent_at)
            while monotonic() < deadline:
                state = self.read_state()
                tcp, _ = self._check_motion_state(state, start.joint_low, start.joint_high,
                                                  start.controller_tool)
                try:
                    speed_monitor.observe(state, tcp)
                except MotionSafetyError:
                    if record is not None:
                        record("traditional_speed_limit_hit", segment=index, joint_deg=state.joint_deg.tolist(),
                               tcp_base_m=tcp.tolist(), joint_limit_deg_s=joint_speed.tolist())
                    raise
                travelled = state.joint_deg - origin
                progress = np.clip((travelled @ delta) / length_squared, 0., 1.)
                if np.max(abs(travelled - progress * delta)) > .35:
                    raise MotionSafetyError("实测关节偏离已预检的插值路径超过 0.35°")
                trajectory = self.read_trajectory()
                if trajectory not in (0, 1):  # 无规划、关节空间规划
                    raise MotionSafetyError("关节运动中检测到非预期轨迹")
                if self._require_collision_protection() != start.collision_stage:
                    raise MotionSafetyError("关节运动期间控制器碰撞防护等级变化")
                interlock()
                if trajectory == 0 and np.max(abs(state.joint_deg - target)) <= .05:
                    self._require_real_mode()
                    if not np.allclose(self._controller_tool(), start.controller_tool, atol=1e-6, rtol=0):
                        raise MotionSafetyError("关节运动期间活动工具系变化")
                    if record is not None:
                        record("traditional_segment_arrived", segment=index, tcp_base_m=tcp.tolist(),
                               joint_deg=state.joint_deg.tolist())
                    return state
                sleep(.02)
            raise HardwareTimeout("关节运动超时")
        except BaseException as exc:
            self._stop_after_motion_error(exc)
            if record is not None:
                record("traditional_stop_ack", segment=index)
            raise

    def move_linear_tcp(self, target_xyz_m, *, speed_pct, action="move", preflight=None, interlock=None,
                        position_tolerance_m=0.001, report=None, target_rpy_rad=None):
        """低速 TCP 直线运动，默认保持当前姿态，也可指定 Grip_plus 目标腕姿。"""
        with self._lock:
            self.require_motion_enabled()
            if not np.isfinite(position_tolerance_m) or not 0 < position_tolerance_m <= 0.001:
                raise MotionSafetyError("TCP 到位容差必须在 (0, 1] mm")
            limits = self._limits
            target = limits.require_in_workspace(target_xyz_m, "目标 TCP")
            preview = self.motion_snapshot()
            target_rotation = None if target_rpy_rad is None else euler_matrix(target_rpy_rad)
            if target_rotation is not None and (preflight is None or not np.allclose(
                    preview.controller_tool, limits.T_flange_tcp, atol=1e-6, rtol=0)):
                raise MotionSafetyError("改变腕姿需要活动 Grip_plus 工具系和整段路径预检")
            limits.require_speed(speed_pct, self.read_max_line_speed())
            target_distance = limits.require_segment(preview.tcp, target)
            if target_distance <= position_tolerance_m and (target_rotation is None or np.allclose(
                    preview.rotation, target_rotation, atol=.005, rtol=0)):
                return preview.state
            details = {"start_tcp_m": preview.tcp.tolist(), "target_tcp_m": target.tolist(),
                       "speed_pct": speed_pct, "max_linear_speed_m_s": limits.max_linear_speed_m_s,
                       "position_tolerance_m": position_tolerance_m}
            if target_rotation is not None:
                details["start_rpy_rad"] = preview.state.controller_pose_m_rad[3:].tolist()
                details["target_rpy_rad"] = list(target_rpy_rad)
            self._confirm_motion(action, details)
            if preflight is not None:
                preflight()
            if interlock is not None:
                interlock()
            start = self.motion_snapshot()
            self.require_same_start(preview, start, position_tolerance_m=position_tolerance_m)
            limits.require_speed(speed_pct, self.read_max_line_speed())
            distance = limits.require_segment(start.tcp, target)
            if distance <= position_tolerance_m and (target_rotation is None or np.allclose(
                    start.rotation, target_rotation, atol=.005, rtol=0)):
                return start.state
            delta = target - start.tcp
            direction = delta / distance if distance else np.zeros(3)
            pose = start.state.controller_pose_m_rad.copy()
            # rm_movel 的目标是活动工具。Grip_plus 活动时这里的差为零，法兰活动时仅换算一次。
            tool_delta = start.controller_tool[:3, 3] - limits.T_flange_tcp[:3, 3]
            pose[:3] = target + start.state.T_base_flange[:3, :3] @ tool_delta
            if target_rotation is not None:
                # 使用与当前读回相邻的欧拉角表达，避免在 ±π 边界请求一整圈旋转。
                pose[3:] += (np.asarray(target_rpy_rad) - pose[3:] + np.pi) % (2 * np.pi) - np.pi
                rotation_span = np.linalg.norm(target_rotation - start.rotation) + .01
            sent_at = monotonic()
            deadline = sent_at + limits.completion_timeout_s
            previous_tcp, previous_started = start.tcp, start.state.request_start_s
            try:
                # 发送开始即视为可能已执行。丢失回执时也要尝试轨迹停止。
                self._send_linear_pose(pose, speed_pct)
                acknowledged_at = monotonic() if report is not None else None
                while monotonic() < deadline:
                    state = self.read_state()
                    tcp, rotation = self._check_motion_state(state, start.joint_low, start.joint_high,
                                                             start.controller_tool)
                    # 以两次查询的最长可能间隔作保守比较，0.1 mm 留给回包量化和抖动。
                    sample_span = state.request_end_s - previous_started
                    travel_m = np.linalg.norm(tcp - previous_tcp)
                    if (sample_span <= 0 or travel_m > limits.max_linear_speed_m_s * sample_span
                            + min(0.0001, position_tolerance_m)):
                        raise MotionSafetyError("相邻回包检测到实测 TCP 线速度超限")
                    previous_tcp, previous_started = tcp, state.request_start_s
                    if target_rotation is None:
                        if not np.allclose(rotation, start.rotation, atol=0.005, rtol=0):
                            raise MotionSafetyError("直线平移中检测到法兰姿态变化")
                    elif max(np.linalg.norm(rotation - start.rotation),
                             np.linalg.norm(rotation - target_rotation)) > rotation_span:
                        raise MotionSafetyError("实测腕姿超出已确认的起止旋转范围")
                    reach = tcp - start.tcp
                    nearest = direction * np.clip(reach @ direction, 0., distance)
                    if np.linalg.norm(reach - nearest) > limits.max_path_error_m:
                        raise MotionSafetyError("实测 TCP 偏离已确认的直线段")
                    trajectory = self.read_trajectory()
                    if trajectory not in (0, 2):  # 无规划、直线规划
                        raise MotionSafetyError("运动中检测到非预期轨迹")
                    self._require_collision_protection()
                    if interlock is not None:
                        interlock()
                    wrist_arrived = target_rotation is None or np.allclose(
                        rotation, target_rotation, atol=.005, rtol=0)
                    if trajectory == 0 and wrist_arrived and np.linalg.norm(target - tcp) <= position_tolerance_m:
                        self._require_real_mode()
                        if not np.allclose(self._controller_tool(), start.controller_tool, atol=1e-6, rtol=0):
                            raise MotionSafetyError("运动期间活动工具系变化")
                        if monotonic() < deadline:
                            if report is not None:
                                report({"requested_delta_m": delta.tolist(), "measured_delta_m": reach.tolist(),
                                        "position_error_m": float(np.linalg.norm(target-tcp)),
                                        "sdk_ack_s": acknowledged_at-sent_at,
                                        "measured_arrival_s": state.request_end_s-sent_at})
                            return state
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        break
                    sleep(min(0.005 if position_tolerance_m < 0.001 else 0.03, remaining))
                raise HardwareTimeout("直线平移超时")
            except BaseException as exc:
                self._stop_after_motion_error(exc)
                raise


def require_grip_plus(arm):
    """核对闭环请求使用实际 Base 工作系和已测 Grip_plus 工具系。"""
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
            raise HardwareError("笛卡尔闭环预检需要控制器 Base 工作系和实测 Grip_plus 工具系")
    return frames
