"""策略只接收显式传感器读数。侧块位姿目前由仿真提供，后续可替换为感知估计。"""
from collections import deque
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from ...robot.control.insertion import ContactGuide, guidance
from .config import AREA_HALF, BLOCK, CENTER, SPACING, DOWN, TABLE, TIP_OFFSET
from .geometry import slot

# 平移单位 m，旋转单位 rad。接触入口的正 Z 满幅可抵消基础下插。
SCALE = np.array([.0018, .0018, .0026, .014, .014, .018])
FIELDS = (('slot_error', 2), ('height', 2), ('gap', 1), ('yaw', 2), ('tilt_yaw', 3),
          ('side_positions', 4), ('jaw', 1), ('wrench', 6), ('tracking', 3), ('base', 6), ('previous', 6))


CONTACT_FIELDS = FIELDS + (('guide', 10), ('contact_history', 30))


class ContactHistory:
    """保留前 1、3、7 步的六维力、位置误差、高度与开口，复位时用首帧填充。"""

    def __init__(self, s):
        radii = np.abs(s.rotations[:, :2]) @ (np.asarray(BLOCK)/2)
        # 按预计推开距离及向通道转正时的外包络，保守估算两侧可用行程。
        travel = max(0., .0215-s.gap)
        end = s.centers[:, :2]-CENTER + np.outer([-travel, travel], s.axis[:2])
        envelope = np.maximum(radii, .020*np.abs(s.axis).sum())
        projected = AREA_HALF-np.abs(end)-envelope
        self.guide = ContactGuide(projected, self.margins(s))
        self.frames = deque(maxlen=8)

    @staticmethod
    def margins(s):
        radii = np.abs(s.rotations[:, :2]) @ (np.asarray(BLOCK)/2)
        return (AREA_HALF-np.abs(s.centers[:, :2]-CENTER)-radii).min(axis=1)

    def observe(self, s, action):
        g = self.guide
        margins = self.margins(s)
        s.base = g.update(s, margins)
        current = s.encode(action)
        row = np.r_[current[15:21], current[:2], current[3:5]]
        if not self.frames:
            self.frames.extend([row]*7)
        self.frames.append(row)
        state = np.clip([g.direction, g.push, g.opened, g.trim/.001, g.moment/.01,
                         g.stalled/14, g.retry, g.retract, *(margins/.002)], -3., 3.)
        return np.concatenate([current, state, *(self.frames[-i-1] for i in (1, 3, 7))]).astype(np.float32)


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

    @cached_property
    def base(self):
        """原版无状态控制。启用历史时由 ContactHistory 写入同帧的接触动作。"""
        return guidance(self.tip, self.rotation, self.center, self.axis, self.gap,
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


def decode(action, height, contact=False):
    # 小幅动作便于毫米级修正，大幅动作保留反向抬升能力，近桌保持时减小抖动。
    gain = .28+.72*np.abs(action)
    taper = np.clip(height/.006, .15, 1.)
    if contact:
        # 近桌面小动作仍可精调，满幅抬升、平移和转动不被高度截断。
        taper = np.maximum(taper, np.abs(action))
    return SCALE*action*gain*taper
