"""单句柄 SDK 通信、状态读回、受保护的关节路径与可选通信查看器。"""

import json
import os
import socket
from collections import deque
from contextlib import contextmanager
from ctypes import byref
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from ipaddress import IPv4Address
from itertools import islice
from math import isfinite
from os import getenv
from pathlib import Path
from threading import Lock, RLock, Thread
from time import monotonic, sleep
from uuid import uuid4

import numpy as np

from . import HardwareError, HardwareTimeout
from .. import REALMAN_HARDWARE, REALMAN_TABLETOP, ROBOT_MODEL
from ..control import ArmState, euler_matrix, modified_dh_transform, transform
from .safety import MotionLimits, MotionSafetyError, MotionSpeedMonitor


def _check_status(operation, status):
    if status == -2:
        raise HardwareTimeout(f"{operation} 接收失败或超时（SDK {status}）")
    if status != 0:
        raise HardwareError(f"{operation} 失败（SDK {status}）")


@lru_cache(maxsize=1)
def _load_sdk(dual=False):
    try:
        sdk = import_module("Robotic_Arm.rm_robot_interface")
    except (ImportError, OSError) as exc:
        raise HardwareError(f"无法加载 RealMan SDK，请安装 硬件依赖 .[hardware] · {exc}") from exc
    # SDK 线程模式是进程全局的。两个 CLI 各自独占进程，不在活动会话间切换。
    if _load_sdk.cache_info().currsize:
        raise HardwareError("切换 SDK 线程模式需要单独启动进程")
    modes = sdk.rm_thread_mode_e
    _check_status("初始化 RealMan SDK", sdk.rm_init(modes.RM_DUAL_MODE_E if dual else modes.RM_SINGLE_MODE_E))
    return sdk


def _load_observer(ip, port):
    if getenv("REALMAN_SDK_OBSERVER"):
        try:
            return _Publisher(_socket_path(), ip, port)
        except OSError:
            return None


class RealManConnection:
    """管理 SDK 生命周期、超时与回包格式，设备驱动解释具体字段。"""

    _session_lock = Lock()

    def __init__(self, ip, port, timeout_ms, *, pose_stream=False):
        self.pose_stream = pose_stream
        self.event_failure = False
        self.ip = str(IPv4Address(ip))
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("控制器端口必须为 1–65535")
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 60_000:
            raise ValueError("控制器通信超时必须为 1–60000 ms")
        self.port = port
        self.timeout_ms = timeout_ms
        self.lock = RLock()
        self._owns_session = False
        self._client = None
        self._sdk = None
        self._observer = None
        self.connected = False

    def _invoke(self, operation, function, *args):
        observer = self._observer
        if observer is None:
            return function(*args)
        try:
            call = observer.begin(operation, args)
        except Exception:
            return function(*args)

        started = monotonic()
        result = error = None
        try:
            result = function(*args)
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                observer.end(call, started, monotonic(), result, error)
            except Exception:
                pass

    def open(self):
        with self.lock:
            if not self._session_lock.acquire(blocking=False):
                raise HardwareError("本进程已有 RealMan 连接")
            self._owns_session = True
            try:
                self._observer = _load_observer(self.ip, self.port)
                self._sdk = _load_sdk(True) if self.pose_stream else _load_sdk()
                self._client = self._sdk.RoboticArm()
                self._client.rm_set_timeout(self.timeout_ms)
                try:
                    handle = self._invoke("rm_create_robot_arm", self._client.rm_create_robot_arm, self.ip, self.port)
                except (ValueError, OSError) as exc:
                    raise HardwareError(f"连接 RealMan {self.ip}:{self.port} 失败 · {exc}") from exc
                if handle.id <= 0:
                    raise HardwareError(f"连接 RealMan {self.ip}:{self.port} 失败（句柄 {handle.id}）")
                self.connected = True
                if self.pose_stream:
                    # C 库持有函数指针，在 SDK 模块上保留强引用直到替换回调。
                    handle_id = handle.id

                    def event(data):
                        if data.handle_id == handle_id and data.event_type == 1 and not data.trajectory_state:
                            self.event_failure = True

                    callback = self._sdk.rm_event_callback_ptr(event)
                    self._client.rm_get_arm_event_call_back(callback)
                    self._sdk._insertion_callback = callback
            except BaseException as exc:
                try:
                    self.close()
                except Exception as close_error:
                    exc.add_note(str(close_error))
                raise

    def close(self):
        with self.lock:
            if not self._owns_session:
                return
            try:
                if self._client is not None and getattr(self._client, "handle", None):
                    _check_status(
                        "断开 RealMan", self._invoke("rm_delete_robot_arm", self._client.rm_delete_robot_arm)
                    )
            finally:
                self.connected = False
                self._client = self._sdk = None
                self._owns_session = False
                self._session_lock.release()
                observer, self._observer = self._observer, None
                if observer is not None:
                    try:
                        observer.close()
                    except Exception:
                        pass

    def _require_connection(self):
        if not self.connected:
            raise HardwareError("RealMan 未连接")

    def read_identity(self):
        with self.lock:
            self._require_connection()
            sdk = self._sdk
            info = sdk.rm_robot_info_t()
            _check_status(
                "rm_get_robot_info",
                self._invoke("rm_get_robot_info", sdk.rm_get_robot_info, self._client.handle, byref(info)),
            )
            return {
                "arm_model_value": info.arm_model,
                "force_type_value": info.force_type,
                "arm_dof": info.arm_dof,
                "controller_generation": info.robot_controller_version,
            }, int(sdk.rm_force_type_e.RM_MODEL_RM_ISF_E)

    def set_receive_timeout(self, timeout_ms):
        """在已独占的连接上调整当前 SDK 接收超时，单位 ms。"""
        with self.lock:
            self._require_connection()
            self._client.rm_set_timeout(timeout_ms)

    def read(self, operation):
        with self.lock:
            self._require_connection()
            status, data = self._invoke(operation, getattr(self._client, operation))
            _check_status(operation, status)
            return data

    def command(self, operation, *args):
        with self.lock:
            self._require_connection()
            _check_status(operation, self._invoke(operation, getattr(self._client, operation), *args))

    def read_trajectory(self):
        with self.lock:
            self._require_connection()
            operation = "rm_get_arm_current_trajectory"
            data = self._invoke(operation, self._client.rm_get_arm_current_trajectory)
            _check_status(operation, data["return_code"])
            return data["trajectory_type"]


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

    def __init__(self, ip, *, port=8080, timeout_ms=500, enable_motion=False, limits=None, confirm=None,
                 pose_stream=False):
        self._connection = RealManConnection(ip, port, timeout_ms, pose_stream=pose_stream)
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
        self._paused = False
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
                self._mdh = np.column_stack(
                    [
                        _six(dh.get("a"), "控制器 DH a"),
                        _six(dh.get("d"), "控制器 DH d"),
                        np.deg2rad(_six(dh.get("alpha"), "控制器 DH alpha")),
                        np.deg2rad(_six(dh.get("offset"), "控制器 DH offset")),
                    ]
                )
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
        if (
            identity["arm_model_value"] != expected.sdk_arm_model_value
            or identity["force_type_value"] != expected_force
            or identity["arm_dof"] != expected.arm_dof
            or identity["controller_generation"] != expected.controller_generation
        ):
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
            return dict(
                dh=self._connection.read("rm_get_DH_data"),
                joint_min_deg=self._connection.read("rm_get_joint_min_pos"),
                joint_max_deg=self._connection.read("rm_get_joint_max_pos"),
                joint_max_speed_deg_s=self._connection.read("rm_get_joint_max_speed"),
            )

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

    def read_force(self):
        """同一 SDK 回包的四个坐标通道，保留主机查询窗口。"""
        with self._lock:
            start = monotonic()
            raw = self._connection.read('rm_get_force_data')
            end = monotonic()
        if not isinstance(raw, dict):
            raise HardwareError('六维力回包无效')
        names = ('force_data', 'zero_force_data', 'work_zero_force_data', 'tool_zero_force_data')
        return {key: _six(raw.get(key), key).copy() for key in names}, (start, end)

    def read_software(self):
        return self._connection.read('rm_get_arm_software_info')

    def _send_pose(self, pose):
        """只接收已预检的 Base/Grip_plus 绝对位姿，米、wxyz，低跟随。"""
        with self._lock:
            self.require_motion_enabled()
            if not self._connection.pose_stream or self._connection.event_failure:
                raise MotionSafetyError('位姿透传会话不可用或收到轨迹失败事件')
            if (np.shape(pose) != (7,) or not np.isfinite(pose).all()
                    or abs(np.linalg.norm(pose[3:]) - 1) > 1e-6):
                raise MotionSafetyError('无效的位姿透传目标')
            self._limits.require_in_workspace(pose[:3], '透传目标')
            self._connection.command('rm_movep_canfd', pose.tolist(), False, 0, 0)

    def require_motion_enabled(self):
        if not self._motion_enabled or self._faulted or self._paused:
            raise MotionSafetyError("运动已禁用、暂停或当前连接已因运动异常锁定")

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
        if tool.get("name") == REALMAN_TABLETOP.tcp_name and np.allclose(
            T_flange_active, self._limits.T_flange_tcp, atol=1e-6, rtol=0
        ):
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
        if np.linalg.norm(pose[:3] - expected[:3, 3]) > 0.001 or not np.allclose(
            rotation, expected[:3, :3], atol=0.005, rtol=0
        ):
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
        if (
            not np.allclose(preview.controller_tool, live.controller_tool, atol=1e-6, rtol=0)
            or np.max(np.abs(preview.state.joint_deg - live.state.joint_deg)) > 0.05
            or np.linalg.norm(preview.tcp - live.tcp) > position_tolerance_m
        ):
            raise MotionSafetyError("人工确认期间关节、TCP 或活动工具系变化，请重新规划")

    def _send_linear_pose(self, pose, speed_pct):
        # 一条独立、无交融、非阻塞的直线。调用方负责确认、路径和反馈检查。
        with self._lock:
            self.require_motion_enabled()
            self._connection.command("rm_movel", pose.tolist(), speed_pct, 0, 0, 0)

    def stop_motion(self, *, pause=False):
        """默认永久锁定本会话。只有插入任务主动暂停时允许复核后发起新运动。"""
        with self._lock:
            if not self._motion_enabled or not self._connection.connected:
                raise MotionSafetyError("轨迹停止需要已启用运动的连接")
            self._paused = pause and self._connection.pose_stream
            if not self._paused:
                self._faulted = True
            try:
                self._connection.command("rm_set_arm_stop")
            except BaseException:
                self._faulted = True
                raise

    def _resume_pose_stream(self):
        with self._lock:
            if (not self._paused or self._faulted or not self._motion_enabled
                    or not self._connection.connected or self._connection.event_failure):
                raise MotionSafetyError("当前透传会话不可恢复")
            self._paused = False

    def _stop_after_motion_error(self, error):
        try:
            self.stop_motion()
        except Exception as stop_error:
            raise MotionSafetyError(
                f"运动异常且控制器未确认轨迹停止，请使用现场急停 · {error} · {stop_error}"
            ) from error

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
            self._confirm_motion(
                action,
                dict(
                    start_joint_deg=preview.state.joint_deg.tolist(),
                    target_joint_deg=targets[-1].tolist(),
                    waypoints_joint_deg=[target.tolist() for target in targets],
                    sdk_commands=[
                        {'name': 'rm_movej', 'args': [point.tolist(), speed_pct, 0, 0, 0]} for point in targets
                    ],
                    speed_pct=speed_pct,
                    tcp_workspace_min_m=limits.workspace_min_m,
                    tcp_workspace_max_m=limits.workspace_max_m,
                    max_tcp_speed_m_s=limits.max_linear_speed_m_s,
                ),
            )
            start = self.motion_snapshot()
            self.require_same_start(preview, start)
            controller_speed = _six(self._connection.read("rm_get_joint_max_speed"), "控制器关节速度上限")
            if np.any(controller_speed <= 0):
                raise MotionSafetyError("控制器关节速度上限无效")
            nominal_speed = controller_speed * (speed_pct / 100)
            # 低速 MoveJ 的控制器插补和采样刷新可略超百分比换算值。
            joint_speed = np.minimum(controller_speed, nominal_speed + np.minimum(0.5, nominal_speed * 0.15))
            for index, target in enumerate(targets):
                if index:
                    start = self.motion_snapshot()
                    if np.max(abs(start.state.joint_deg - targets[index - 1])) > 0.05:
                        raise MotionSafetyError("上一关节段停点发生变化")
                if preview.collision_stage != start.collision_stage or not np.array_equal(
                    preview.controller_tool, start.controller_tool
                ):
                    raise MotionSafetyError("关节路径运行期间碰撞等级或工具坐标系变化")
                if np.any((target < start.joint_low) | (target > start.joint_high)):
                    raise MotionSafetyError("关节运动目标超出控制器关节限位")
                preflight(start, target)
                interlock()
                state = self._follow_joint_segment(
                    start, target, speed_pct, joint_speed, interlock, record=record, index=index
                )
            return state

    def _follow_joint_segment(self, start, target, speed_pct, joint_speed, interlock, *, record, index):
        limits = self._limits
        origin = start.state.joint_deg
        delta = target - origin
        if np.max(abs(delta)) <= 0.05:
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
                tcp, _ = self._check_motion_state(state, start.joint_low, start.joint_high, start.controller_tool)
                try:
                    speed_monitor.observe(state, tcp)
                except MotionSafetyError:
                    if record is not None:
                        record(
                            "traditional_speed_limit_hit",
                            segment=index,
                            joint_deg=state.joint_deg.tolist(),
                            tcp_base_m=tcp.tolist(),
                            joint_limit_deg_s=joint_speed.tolist(),
                        )
                    raise
                travelled = state.joint_deg - origin
                progress = np.clip((travelled @ delta) / length_squared, 0.0, 1.0)
                if np.max(abs(travelled - progress * delta)) > 0.35:
                    raise MotionSafetyError("实测关节偏离已预检的插值路径超过 0.35°")
                trajectory = self.read_trajectory()
                if trajectory not in (0, 1):  # 无规划、关节空间规划
                    raise MotionSafetyError("关节运动中检测到非预期轨迹")
                if self._require_collision_protection() != start.collision_stage:
                    raise MotionSafetyError("关节运动期间控制器碰撞防护等级变化")
                interlock()
                if trajectory == 0 and np.max(abs(state.joint_deg - target)) <= 0.05:
                    self._require_real_mode()
                    if not np.allclose(self._controller_tool(), start.controller_tool, atol=1e-6, rtol=0):
                        raise MotionSafetyError("关节运动期间活动工具系变化")
                    if record is not None:
                        record(
                            "traditional_segment_arrived",
                            segment=index,
                            tcp_base_m=tcp.tolist(),
                            joint_deg=state.joint_deg.tolist(),
                        )
                    return state
                sleep(0.02)
            raise HardwareTimeout("关节运动超时")
        except BaseException as exc:
            self._stop_after_motion_error(exc)
            if record is not None:
                record("traditional_stop_ack", segment=index)
            raise


def require_grip_plus(arm):
    """核对闭环请求使用实际 Base 工作系和已测 Grip_plus 工具系。"""
    frames = arm.read_frames()
    # 分段动作允许 Arm_Tip；策略固定观测和反馈契约要求实际 Grip_plus。
    expected = {
        "work": ("Base", [0.0] * 6),
        "tool": (REALMAN_TABLETOP.tcp_name, [0.0, 0.0, REALMAN_TABLETOP.flange_tcp_m, 0.0, 0.0, 0.0]),
    }
    for key, (name, pose) in expected.items():
        frame = frames.get(key, {})
        if not isinstance(frame, dict):
            raise HardwareError("控制器活动坐标系回包无效")
        value = np.asarray(frame.get("pose"), dtype=float)
        if frame.get("name") != name or value.shape != (6,) or not np.allclose(value, pose, atol=1e-6, rtol=0):
            raise HardwareError("笛卡尔闭环预检需要控制器 Base 工作系和实测 Grip_plus 工具系")
    return frames


def add_arm_arguments(parser, *, required):
    parser.add_argument("--ip", required=required, help="实际机械臂的 IPv4 地址")
    parser.add_argument("--port", type=int, default=8080, help="控制器端口（默认 8080）")
    parser.add_argument("--arm-timeout-ms", type=int, default=500, help="控制器回包超时（ms）")


_PACKET_BYTES = 4096
_HISTORY = 200
_UNKNOWN = '未获取'
_OPEN, _CLOSE = 'rm_create_robot_arm', 'rm_delete_robot_arm'
_INFO, _TRAJECTORY = 'rm_get_robot_info', 'rm_get_arm_current_trajectory'


def _socket_path():
    runtime = os.getenv('XDG_RUNTIME_DIR') or f'/tmp/realman-monitor-{os.geteuid()}'
    path = os.getenv('REALMAN_MONITOR_SOCKET') or Path(runtime) / 'realman-communication.sock'
    return Path(path).expanduser().absolute()


def _snapshot(value, depth=3):
    """只复制有限的普通 Python 值，回包可以继续由原调用方处理。"""
    kind = type(value)
    if value is None or kind is bool:
        return value
    if kind is int:
        return value if value.bit_length() <= 64 else None
    if kind is float:
        return value if isfinite(value) else None
    if kind is str:
        return value if len(value) <= 128 else value[:128] + '…'
    if depth > 0 and kind in (list, tuple):
        return [_snapshot(item, depth - 1) for item in value[:16]]
    if depth > 0 and kind is dict:
        return {key[:64]: _snapshot(item, depth - 1) for key, item in islice(value.items(), 16) if type(key) is str}
    return None


class _Publisher:
    def __init__(self, path, ip, port):
        self.path = str(path)
        self.source = dict(session=uuid4().hex, origin=monotonic(), ip=ip, port=port)
        self.connection = 'SDK 未连接'
        self.events = deque(maxlen=128)
        self.seq = 0
        self.closed = False
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK)
        self.worker = Thread(target=self._send, name='realman-communication', daemon=True)
        try:
            self.worker.start()
        except BaseException:
            self.socket.close()
            raise

    def _publish(self, kind, stamp, **fields):
        self.seq += 1
        # 单生产者追加、单消费者取出。满队列自动淘汰旧事件。
        self.events.append(dict(self.source, seq=self.seq, kind=kind, t=stamp, connection=self.connection, **fields))

    def begin(self, operation, arguments):
        call_id = self.seq + 1
        if operation == _OPEN:
            self.connection = '正在连接'
        elif operation == _CLOSE:
            self.connection = '正在断开'
        payload = None if operation == _INFO else _snapshot(arguments)
        self._publish('begin', monotonic(), call=call_id, operation=operation, arguments=payload, state='等待返回')
        info = getattr(arguments[1], '_obj', None) if operation == _INFO else None
        return call_id, operation, info

    def end(self, call, started, ended, result, error):
        call_id, operation, info = call
        code, data = result, None
        if operation == _OPEN:
            handle = getattr(result, 'id', None)
            connected = type(handle) is int and handle > 0
            self.connection = 'SDK 已连接' if connected else '连接未确认'
            code, data = None, {'handle_id': handle}
        elif operation == _CLOSE:
            self.connection = 'SDK 已断开' if result == 0 else '断开未确认'
        elif operation == _INFO and result == 0:
            fields = ('arm_model', 'force_type', 'arm_dof', 'robot_controller_version')
            data = {field: getattr(info, field, None) for field in fields}
        elif operation == _TRAJECTORY and type(result) is dict:
            code, data = result.get('return_code'), result
        elif type(result) in (list, tuple) and len(result) == 2:
            code, data = result

        if error is not None:
            message = error.args[0] if error.args and type(error.args[0]) is str else ''
            state, code, data = '调用异常', None, f'{type(error).__name__} {message}'.strip()[:180]
        elif operation == _OPEN:
            state = 'SDK 已确认' if connected else '连接未确认'
        elif type(code) is int:
            state = {0: 'SDK 已确认', -2: '接收失败或超时'}.get(code, 'SDK 返回失败')
        else:
            state = '结果未获取'
            code, data = None, result if data is None else data
        self._publish(
            'end',
            ended,
            call=call_id,
            operation=operation,
            started=started,
            code=_snapshot(code),
            result=_snapshot(data),
            state=state,
        )

    def _send(self):
        encode = json.JSONEncoder(ensure_ascii=False, separators=(',', ':')).encode
        with self.socket:
            while True:
                try:
                    row = self.events.popleft()
                except IndexError:
                    if self.closed and not self.events:
                        return
                    sleep(0.004)
                    continue
                try:
                    packet = encode(row).encode()
                    if len(packet) <= _PACKET_BYTES:
                        self.socket.sendto(packet, self.path)
                except (OSError, TypeError, ValueError):
                    # 查看器缺席或接收队列已满时继续处理后续事件。
                    pass

    def close(self):
        self.closed = True
        self.worker.join(0.04)
