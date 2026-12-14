"""臂爪控制器回读与笛卡尔反馈。T_A_B 将 B 系向量变换到 A 系。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArmState:
    joint_deg: np.ndarray
    controller_pose_m_rad: np.ndarray
    T_base_flange: np.ndarray
    error_codes: tuple[int, ...]
    request_start_s: float
    request_end_s: float

    @property
    def timestamp_s(self):
        """控制器查询收发中点，使用主机单调时钟，单位秒。"""
        return (self.request_start_s + self.request_end_s) / 2


@dataclass(frozen=True)
class GripperState:
    online: bool
    enabled: bool
    opening_raw: int
    force_g: int
    temperature_c: int
    mode: int
    error: int
    timestamp_s: float


@dataclass(frozen=True)
class CartesianFeedback:
    """同一控制时刻的实测 TCP、开口、控制器参考与可选的夹持确认。"""

    timestamp_s: float
    tcp_base_m: np.ndarray
    tcp_velocity_base_m_s: np.ndarray
    gripper_width_m: float
    gripper_width_velocity_m_s: float
    jaw_reference_m: float
    tcp_reference_base_m: np.ndarray
    ik_fraction: float
    grip_contact: bool | None = None

    def __post_init__(self):
        for name in ('tcp_base_m', 'tcp_velocity_base_m_s', 'tcp_reference_base_m'):
            vector = np.asarray(getattr(self, name), dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f'{name} requires a measured or controller-reported finite Base vector')
            object.__setattr__(self, name, vector)
        for name in ('timestamp_s', 'gripper_width_m', 'gripper_width_velocity_m_s', 'jaw_reference_m', 'ik_fraction'):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != () or not np.isfinite(value):
                raise ValueError(f'{name} requires a finite value in the agreed SI units')
            object.__setattr__(self, name, value.item())
        # 物理仿真可能读到受压的微小有符号间距，参考值仍必须是非负米值。
        if self.jaw_reference_m < 0 or not 0 <= self.ik_fraction <= 1:
            raise ValueError('Jaw reference must be non-negative and the IK fraction must be in [0, 1]')
        if self.grip_contact is not None and type(self.grip_contact) is not bool:
            raise ValueError('Gripper contact feedback must be boolean or unavailable')
