"""策略只接收显式传感器读数。侧块位姿目前由仿真提供，后续可替换为感知估计。"""
from dataclasses import dataclass
import numpy as np
from ...robot.control.insertion import guidance
from .config import CENTER, SPACING, DOWN, TABLE, TIP_OFFSET
from .geometry import slot

# 平移单位 m，旋转单位 rad。接触入口的正 Z 满幅可抵消基础下插。
SCALE = np.array([.0018, .0018, .0026, .014, .014, .018])
FIELDS = (('slot_error', 2), ('height', 2), ('gap', 1), ('yaw', 2), ('tilt_yaw', 3),
          ('side_positions', 4), ('jaw', 1), ('wrench', 6), ('tracking', 3), ('base', 6), ('previous', 6))


@dataclass
class Sensors:
    tcp: np.ndarray
    tool: np.ndarray
    reference: np.ndarray
    width: float
    wrench: np.ndarray
    centers: np.ndarray
    rotations: np.ndarray

    def __post_init__(self):
        # 从本体与预夹持几何估计插入端，不读取仿真夹持滑移真值。
        self.rotation = self.tool @ DOWN
        self.offset = self.tool[:, 2]*TIP_OFFSET
        self.tip = self.tcp+self.offset-[0., 0., TABLE]
        self.center, self.axis, self.gap, self.yaw = slot(self.centers, self.rotations)
        self.base = guidance(self.tip, self.rotation, self.center, self.axis, self.gap,
                             self.wrench[2], self.reference-self.tcp)

    def encode(self, previous):
        h = self.tip[2]
        obs = np.r_[(self.center[:2]-self.tip[:2])/.003, h/.04, (h-.04)/.005,
                    (self.gap-.02)/.005, self.yaw/.15, self.rotation[:2, 2]/.05,
                    self.rotation[1, 0]/.15,
                    ((self.centers[:, :2]-CENTER-[[-SPACING/2, 0.], [SPACING/2, 0.]])/.005).ravel(),
                    (self.width-.04)/.001,
                    self.wrench/[.5, .5, .8, .12, .12, .03], (self.reference-self.tcp)/.004,
                    self.base/SCALE, previous]
        return np.clip(obs, -3., 3.).astype(np.float32)


def decode(action, height):
    # 小幅动作便于毫米级修正，大幅动作保留反向抬升能力，近桌保持时减小抖动。
    gain = .28+.72*np.abs(action)
    return SCALE*action*gain*np.clip(height/.006, .15, 1.)
