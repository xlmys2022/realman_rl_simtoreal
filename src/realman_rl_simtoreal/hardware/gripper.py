"""EG2-4C2 状态和夹爪指令，与机械臂共用控制器句柄。"""

from time import monotonic, sleep

import numpy as np

from ..robot.model.state import GripperState
from . import HardwareError, HardwareTimeout
from .realman import RealManArm
from .safety import GripperLimits, GripperOpeningLimits, MotionSafetyError


# 现场夹爪到位后可能处于张开、闭合或停止状态，开口仍需实测核对。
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
            return GripperState(bool(online), bool(enabled), int(raw["actpos"]),
                                int(raw["current_force"]), int(raw["temperature"]),
                                int(raw["mode"]), int(raw["error"]), (began + ended) / 2)
        except (KeyError, ValueError, TypeError) as exc:
            raise HardwareError("夹爪回包缺少有效状态字段") from exc

    def _require_calibrated(self, *, opening_only=False):
        if opening_only and isinstance(self._limits, GripperOpeningLimits):
            return self._limits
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

    def _at_open(self, state):
        lo, hi = self._limits.open_feedback_raw
        return state.mode == 1 and lo <= state.opening_raw <= hi

    def has_grip(self, state):
        lo, hi = self._limits.held_feedback_raw
        force_lo, force_hi = self._limits.held_force_g
        return state.mode == 6 and lo <= state.opening_raw <= hi and force_lo <= state.force_g <= force_hi

    def require_open(self):
        """复核张满的原始位置值和厂商空闲状态。"""
        self._require_calibrated(opening_only=True)
        state = self._require_healthy()
        if not self._at_open(state):
            raise MotionSafetyError(f"夹爪未张满至已验收的状态 · {state}")
        return state

    def require_holding(self):
        """力控停止、夹指开口和力反馈须同时匹配实物夹持。"""
        self._require_calibrated()
        state = self._require_healthy()
        if not self.has_grip(state):
            raise MotionSafetyError(f"夹爪回读未确认实物夹持 · {state}")
        return state

    def open_max(self, *, preflight=None):
        with self._arm._lock:
            self._arm.require_motion_enabled()
            limits = self._require_calibrated(opening_only=True)
            return self._act("open", "rm_set_gripper_release", (limits.open_speed_raw,), self._at_open,
                             preflight)

    def close_on_object(self, *, preflight=None):
        with self._arm._lock:
            self._arm.require_motion_enabled()
            limits = self._require_calibrated()
            # 单次力控闭合在力阈值处停止，后续抬升持续检查实际开口和力回读。
            return self._act("close", "rm_set_gripper_pick", (limits.close_speed_raw, limits.close_force_raw),
                             self.has_grip, preflight)

    def _send_position(self, position_raw):
        """已通过回合确认与净距限幅的位置目标，等待 SDK 设置回执。"""
        with self._arm._lock:
            self._arm.require_motion_enabled()
            self._require_calibrated()
            if type(position_raw) is not int or not 1 <= position_raw <= 1000:
                raise MotionSafetyError("夹爪位置指令必须为 1–1000 的实测位置量")
            self._arm._connection.command("rm_set_gripper_position", position_raw, False, 1)

    def _send_force_pick(self, *, continuous=False):
        """按现场限制执行力控夹取，调用方负责运动确认和回读。"""
        with self._arm._lock:
            self._arm.require_motion_enabled()
            limits = self._require_calibrated()
            command = 'rm_set_gripper_pick_on' if continuous else 'rm_set_gripper_pick'
            self._arm._connection.command(command, limits.close_speed_raw, limits.close_force_raw, False, 1)

    def prepare_position(self, position_raw, *, reached):
        """人工确认后，将停稳的空爪设到单个已标定的 SDK 位置。"""
        with self._arm._lock:
            self._arm.require_motion_enabled()
            self._require_calibrated()
            return self._act("prepare_jaw", "rm_set_gripper_position", (position_raw,), reached, None)

    def _act(self, action, sdk_command, command_args, reached, preflight):
        arm, limits = self._arm, self._limits
        preview = arm.motion_snapshot()
        jaw = self._require_healthy()
        if action in ("open", "prepare_jaw") and reached(jaw):
            return jaw
        if jaw.mode in (4, 5) or (action == "close" and not self._at_open(jaw)):
            raise MotionSafetyError("夹爪必须静止，夹取前须确认已张满")
        details = {"tcp_m": preview.tcp.tolist(), "opening_raw": jaw.opening_raw,
                   "sdk_command": {"name": sdk_command, "args": [*command_args, False, 1]}}
        details["target_position_raw" if action == "prepare_jaw" else "speed_raw"] = command_args[0]
        if action == "close":
            details["force_command_raw"] = command_args[1]
        arm._confirm_motion(action, details)
        if preflight is not None:
            preflight()
        start = arm.motion_snapshot()
        arm.require_same_start(preview, start)
        fresh = self._require_healthy()
        if fresh.mode != jaw.mode or fresh.opening_raw != jaw.opening_raw:
            raise MotionSafetyError("人工确认期间夹爪状态变化")
        deadline = monotonic() + limits.completion_timeout_s
        try:
            # False/1 等待设置回执，不以该回执判定动作结束。1001 一类读回值从不作为参数发送。
            if action == "prepare_jaw":
                self._send_position(command_args[0])
            elif action == "close":
                self._send_force_pick()
            else:
                arm._connection.command(sdk_command, *command_args, False, 1)
            good_reads = 0
            while monotonic() < deadline:
                state = self._require_healthy()
                actual = arm.read_state()
                if (any(actual.error_codes) or np.max(np.abs(actual.joint_deg - start.state.joint_deg)) > 0.05
                        or arm.read_trajectory() != 0):
                    raise MotionSafetyError("夹爪动作期间机械臂出现运动或报错")
                good_reads = good_reads + 1 if reached(state) else 0
                if good_reads >= 2 and monotonic() < deadline:
                    return state
                if action == "close" and (state.mode == 2 or (state.mode == 6 and not reached(state))):
                    raise MotionSafetyError(f"闭合结束时未确认实物夹持 · {state}")
                sleep(max(0., min(0.03, deadline - monotonic())))
            raise HardwareTimeout("夹爪动作超时")
        except BaseException as exc:
            arm._faulted = True
            # 内置协议没有独立的夹爪停止指令。保持故障锁定，现场人员处理夹爪状态。
            raise MotionSafetyError(f"夹爪动作中止且本会话已锁定，请用现场停止装置并核查夹爪 · {exc or type(exc).__name__}") from exc
