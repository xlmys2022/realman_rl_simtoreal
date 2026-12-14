"""EG2-4C2 现场夹指内侧净距标定，仅做米制换算。

实测净距分别与 actpos 或实际发送的位置指令配对。张开可以显式复用闭合
曲线。本模块不控制设备，也不外推。
"""

from bisect import bisect_right
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

from ..robot.model.realman_config import REALMAN_TABLETOP
from ..robot.perception.calibration import CalibrationError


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
    if (any(start == end for start, end in zip(gap, gap[1:]))
            or not (all(d > 0 for d in differences) or all(d < 0 for d in differences))):
        raise CalibrationError(f"{label} 净距必须互异，原始值必须严格单调且可逆")
    return _Axis(gap, raw)


def _load_direction(rows, name):
    if not isinstance(rows, list) or len(rows) < 2:
        raise CalibrationError(f"samples.{name} 至少需要两个现场实测样本")
    feedback, command = [], []
    for row in rows:
        if (not isinstance(row, dict) or "gap_m" not in row
                or not ({"feedback_raw", "command_raw"} & row.keys())
                or set(row) - {"gap_m", "feedback_raw", "command_raw"}):
            raise CalibrationError(f"samples.{name} 样本需要 gap_m 和 feedback_raw 或 command_raw")
        gap = _physical_gap(row["gap_m"])
        if "feedback_raw" in row:
            feedback.append((gap, _feedback_raw(row["feedback_raw"])))
        if "command_raw" in row:
            command.append((gap, _command_raw(row["command_raw"])))
    if len(feedback) < 2:
        raise CalibrationError(f"samples.{name} 至少需要两个实测 feedback_raw 样本")
    return _Direction(_axis(feedback, f"{name} feedback_raw"),
                      _axis(command, f"{name} command_raw") if len(command) >= 2 else None)


def load_gripper_calibration(path) -> GripperGapCalibration:
    """加载实测 JSON。开口字段可显式设为 reuse_closing。"""
    path = Path(path).expanduser().resolve()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if (not isinstance(data, dict) or set(data) != {"schema_version", "gripper_model", "source", "samples"}
                or type(data["schema_version"]) is not int or data["schema_version"] != 1
                or data["gripper_model"] != "EG2-4C2"):
            raise CalibrationError("需要 schema_version=1 的 EG2-4C2 标定")
        source = data["source"]
        if (not isinstance(source, dict) or set(source) != {"type", "record"}
                or source["type"] != "field_measurement"
                or not isinstance(source["record"], str) or not source["record"].strip()):
            raise CalibrationError("source 需说明 field_measurement 和对应的实测记录")
        samples = data["samples"]
        if not isinstance(samples, dict) or set(samples) != {"opening", "closing"}:
            raise CalibrationError("samples 必须分别包含 opening 和 closing")
        closing = _load_direction(samples["closing"], "closing")
        opening_uses_closing = samples["opening"] == "reuse_closing"
        opening = closing if opening_uses_closing else _load_direction(samples["opening"], "opening")
        if opening.feedback.increasing != closing.feedback.increasing:
            raise CalibrationError("开夹、闭夹回读轴方向不一致")
        if (opening.command is not None and closing.command is not None
                and opening.command.increasing != closing.command.increasing):
            raise CalibrationError("开夹、闭夹指令轴方向不一致")
        return GripperGapCalibration(path, source["record"], opening, closing, opening_uses_closing)
    except (OSError, ValueError) as exc:
        raise CalibrationError(f"无法加载实测夹爪标定 {path} · {exc}") from exc
