"""夹爪双向标定、状态和受保护的实机指令。"""

import json
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep
from typing import Literal

import numpy as np

from . import HardwareError, HardwareTimeout
from .. import REALMAN_TABLETOP
from ..control import GripperState
from ..vision import CalibrationError
from .arm import RealManArm
from .safety import GripperLimits, MotionSafetyError

JawDirection = Literal["opening", "closing"]


def _physical_gap(value):
    if type(value) not in (int, float) or not 0 <= value <= REALMAN_TABLETOP.gripper_measured_open_gap_m:
        raise CalibrationError("gap_m 必须是现场夹指内侧净距，使用米并落在实测物理开口范围内")
    return float(value)


def _feedback_raw(value):
    if type(value) is not int or not -(2**31) <= value < 2**31:
        raise CalibrationError("feedback_raw 必须是 SDK actpos 原始整数")
    return value


def _command_raw(value):
    if type(value) is not int or not 1 <= value <= 1000:
        raise CalibrationError("command_raw 必须是实测所用的 SDK 位置指令整数（1–1000）")
    return value


def _interpolate(value, domain, values, label):
    if not domain[0] <= value <= domain[-1]:
        raise CalibrationError(f"{label} 超出实测覆盖范围 [{domain[0]}, {domain[-1]}]")
    if value == domain[-1]:
        return float(values[-1])
    index = bisect_right(domain, value) - 1
    fraction = (value - domain[index]) / (domain[index + 1] - domain[index])
    return values[index] + fraction * (values[index + 1] - values[index])


@dataclass(frozen=True)
class _Axis:
    gaps_m: tuple[float, ...]
    raw: tuple[int, ...]

    @property
    def increasing(self):
        return self.raw[0] < self.raw[-1]

    def gap_for_raw(self, raw, label):
        if self.increasing:
            return _interpolate(raw, self.raw, self.gaps_m, label)
        return _interpolate(raw, self.raw[::-1], self.gaps_m[::-1], label)


@dataclass(frozen=True)
class _Direction:
    feedback: _Axis
    command: _Axis | None


@dataclass(frozen=True)
class GripperGapCalibration:
    """以开夹或闭夹方向区分回差，静止时调用者沿用最近的已知方向。"""

    path: Path
    record: str
    opening: _Direction
    closing: _Direction
    opening_uses_closing: bool = False

    def _direction(self, direction):
        if direction == "opening":
            return self.opening
        if direction == "closing":
            return self.closing
        raise CalibrationError("夹爪测量方向必须明确为 opening 或 closing")

    def _command_axis(self, direction):
        axis = self._direction(direction).command
        if axis is None:
            raise CalibrationError(f"{direction} 缺少可逆的位置指令与净距实测映射")
        return axis

    @property
    def has_command_mapping(self):
        """两方向均有可逆实测指令映射，覆盖范围仍需单独核对。"""
        return self.opening.command is not None and self.closing.command is not None

    def gap_from_feedback(self, raw: int, direction: JawDirection) -> float:
        """将控制器 actpos 转为米制实际开口。"""
        return self._direction(direction).feedback.gap_for_raw(_feedback_raw(raw), "feedback_raw")

    def gap_from_command(self, raw: int, direction: JawDirection) -> float:
        """返回已接受的 SDK 整数指令在实测曲线上的米制参考。"""
        return self._command_axis(direction).gap_for_raw(_command_raw(raw), "command_raw")

    def command_for_gap(self, gap_m: float, direction: JawDirection) -> int:
        """根据单独标定的指令曲线取最近 SDK 整数。调用方负责限幅和执行。"""
        axis = self._command_axis(direction)
        return round(_interpolate(_physical_gap(gap_m), axis.gaps_m, axis.raw, "gap_m"))

    def require_coverage(self, min_gap_m: float, max_gap_m: float, *, require_commands: bool = False):
        """验证两方向均覆盖策略的米制开口区间。"""
        low, high = _physical_gap(min_gap_m), _physical_gap(max_gap_m)
        if not low < high:
            raise CalibrationError("夹爪覆盖范围的下限必须小于上限")
        for name in ("opening", "closing"):
            axes = [("回读", self._direction(name).feedback)]
            if require_commands:
                axes.append(("指令", self._command_axis(name)))
            for label, axis in axes:
                if low < axis.gaps_m[0] or high > axis.gaps_m[-1]:
                    raise CalibrationError(
                        f"{name} {label}仅实测覆盖 {axis.gaps_m[0]}–{axis.gaps_m[-1]} m，"
                        f"未达到策略要求 {low}–{high} m"
                    )


def _axis(samples, label):
    points = sorted(samples)
    gap, raw = zip(*points, strict=True)
    differences = [end - start for start, end in zip(raw, raw[1:])]
    if any(start == end for start, end in zip(gap, gap[1:])) or not (
        all(d > 0 for d in differences) or all(d < 0 for d in differences)
    ):
        raise CalibrationError(f"{label} 净距必须互异，原始值必须严格单调且可逆")
    return _Axis(gap, raw)


def _load_direction(rows, name):
    if not isinstance(rows, list) or len(rows) < 2:
        raise CalibrationError(f"samples.{name} 至少需要两个现场实测样本")
    feedback, command = [], []
    for row in rows:
        if (
            not isinstance(row, dict)
            or "gap_m" not in row
            or not ({"feedback_raw", "command_raw"} & row.keys())
            or set(row) - {"gap_m", "feedback_raw", "command_raw"}
        ):
            raise CalibrationError(f"samples.{name} 样本需要 gap_m 和 feedback_raw 或 command_raw")
        gap = _physical_gap(row["gap_m"])
        if "feedback_raw" in row:
            feedback.append((gap, _feedback_raw(row["feedback_raw"])))
        if "command_raw" in row:
            command.append((gap, _command_raw(row["command_raw"])))
    if len(feedback) < 2:
        raise CalibrationError(f"samples.{name} 至少需要两个实测 feedback_raw 样本")
    return _Direction(
        _axis(feedback, f"{name} feedback_raw"), _axis(command, f"{name} command_raw") if len(command) >= 2 else None
    )


def load_gripper_calibration(path) -> GripperGapCalibration:
    """加载实测 JSON。开口字段可显式设为 reuse_closing。"""
    path = Path(path).expanduser().resolve()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if (
            not isinstance(data, dict)
            or set(data) != {"schema_version", "gripper_model", "source", "samples"}
            or type(data["schema_version"]) is not int
            or data["schema_version"] != 1
            or data["gripper_model"] != "EG2-4C2"
        ):
            raise CalibrationError("需要 schema_version=1 的 EG2-4C2 标定")
        source = data["source"]
        if (
            not isinstance(source, dict)
            or set(source) != {"type", "record"}
            or source["type"] != "field_measurement"
            or not isinstance(source["record"], str)
            or not source["record"].strip()
        ):
            raise CalibrationError("source 需说明 field_measurement 和对应的实测记录")
        samples = data["samples"]
        if not isinstance(samples, dict) or set(samples) != {"opening", "closing"}:
            raise CalibrationError("samples 必须分别包含 opening 和 closing")
        closing = _load_direction(samples["closing"], "closing")
        opening_uses_closing = samples["opening"] == "reuse_closing"
        opening = closing if opening_uses_closing else _load_direction(samples["opening"], "opening")
        if opening.feedback.increasing != closing.feedback.increasing:
            raise CalibrationError("开夹、闭夹回读轴方向不一致")
        if (
            opening.command is not None
            and closing.command is not None
            and opening.command.increasing != closing.command.increasing
        ):
            raise CalibrationError("开夹、闭夹指令轴方向不一致")
        return GripperGapCalibration(path, source["record"], opening, closing, opening_uses_closing)
    except (OSError, ValueError) as exc:
        raise CalibrationError(f"无法加载实测夹爪标定 {path} · {exc}") from exc


JAW_IDLE_MODES = (1, 2, 3)


class RealManGripper:
    """EG2-4C2 内置协议，复用机械臂连接、会话锁和人工确认。"""

    def __init__(self, arm: RealManArm, *, limits=None):
        self._arm = arm
        self._limits = limits

    def read_state(self):
        with self._arm._lock:
            began = monotonic()
            raw = self._arm._connection.read("rm_get_gripper_state")
            ended = monotonic()
        try:
            online, enabled = raw["status"], raw["enable_state"]
            if online not in (0, 1) or enabled not in (0, 1):
                raise ValueError("status / enable_state")
            # actpos 是原始开口量。毫米换算需要单独的实测开口标定。
            return GripperState(
                bool(online),
                bool(enabled),
                int(raw["actpos"]),
                int(raw["current_force"]),
                int(raw["temperature"]),
                int(raw["mode"]),
                int(raw["error"]),
                (began + ended) / 2,
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise HardwareError("夹爪回包缺少有效状态字段") from exc

    def _require_calibrated(self):
        if not isinstance(self._limits, GripperLimits):
            raise MotionSafetyError("夹爪动作需要现场实测的 GripperLimits")
        return self._limits

    @staticmethod
    def verify_ready(state):
        """核对只读夹爪状态是否允许进入后续预检。"""
        if not state.online or not state.enabled or state.error or state.mode not in range(1, 7):
            raise MotionSafetyError(f"夹爪状态异常 · {state}")
        return state

    def _require_healthy(self):
        return self.verify_ready(self.read_state())

    def has_grip(self, state):
        lo, hi = self._limits.held_feedback_raw
        force_lo, force_hi = self._limits.held_force_g
        return state.mode == 6 and lo <= state.opening_raw <= hi and force_lo <= state.force_g <= force_hi

    def require_holding(self):
        """力控停止、夹指开口和力反馈须同时匹配实物夹持。"""
        self._require_calibrated()
        state = self._require_healthy()
        if not self.has_grip(state):
            raise MotionSafetyError(f"夹爪回读未确认实物夹持 · {state}")
        return state

    def _send_position(self, position_raw):
        """已通过回合确认与净距限幅的位置目标，等待 SDK 设置回执。"""
        with self._arm._lock:
            self._arm.require_motion_enabled()
            self._require_calibrated()
            if type(position_raw) is not int or not 1 <= position_raw <= 1000:
                raise MotionSafetyError("夹爪位置指令必须为 1–1000 的实测位置量")
            self._arm._connection.command("rm_set_gripper_position", position_raw, False, 1)

    def _send_force_pick(self):
        """按现场限制执行力控夹取，调用方负责运动确认和回读。"""
        with self._arm._lock:
            self._arm.require_motion_enabled()
            limits = self._require_calibrated()
            command = 'rm_set_gripper_pick_on'
            self._arm._connection.command(command, limits.close_speed_raw, limits.close_force_raw, False, 1)

    def prepare_position(self, position_raw, *, reached):
        """人工确认后，将停稳的空爪设到单个已标定的 SDK 位置。"""
        with self._arm._lock:
            self._arm.require_motion_enabled()
            self._require_calibrated()
            return self._prepare(position_raw, reached)

    def _prepare(self, position_raw, reached):
        arm, limits = self._arm, self._limits
        preview = arm.motion_snapshot()
        jaw = self._require_healthy()
        if reached(jaw):
            return jaw
        if jaw.mode in (4, 5):
            raise MotionSafetyError("夹爪必须静止")
        arm._confirm_motion(
            "prepare_jaw",
            dict(
                tcp_m=preview.tcp.tolist(),
                opening_raw=jaw.opening_raw,
                target_position_raw=position_raw,
                sdk_command=dict(name="rm_set_gripper_position", args=[position_raw, False, 1]),
            ),
        )
        start = arm.motion_snapshot()
        arm.require_same_start(preview, start)
        fresh = self._require_healthy()
        if fresh.mode != jaw.mode or fresh.opening_raw != jaw.opening_raw:
            raise MotionSafetyError("人工确认期间夹爪状态变化")
        deadline = monotonic() + limits.completion_timeout_s
        try:
            # False/1 等待设置回执，不以该回执判定动作结束。1001 一类读回值从不作为参数发送。
            self._send_position(position_raw)
            good_reads = 0
            while monotonic() < deadline:
                state = self._require_healthy()
                actual = arm.read_state()
                if (
                    any(actual.error_codes)
                    or np.max(np.abs(actual.joint_deg - start.state.joint_deg)) > 0.05
                    or arm.read_trajectory() != 0
                ):
                    raise MotionSafetyError("夹爪动作期间机械臂出现运动或报错")
                good_reads = good_reads + 1 if reached(state) else 0
                if good_reads >= 2 and monotonic() < deadline:
                    return state
                sleep(max(0.0, min(0.03, deadline - monotonic())))
            raise HardwareTimeout("夹爪动作超时")
        except BaseException as exc:
            arm._faulted = True
            # 内置协议没有独立的夹爪停止指令。保持故障锁定，现场人员处理夹爪状态。
            raise MotionSafetyError(
                f"夹爪动作中止且本会话已锁定，请用现场停止装置并核查夹爪 · {exc or type(exc).__name__}"
            ) from exc
