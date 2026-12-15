"""策略只接收显式传感器读数。初始几何来自腕部视觉，之后由力觉与运动反馈更新。"""
from collections import deque
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from ...robot.control.insertion import ContactGuide, guidance
from ...robot.control.kinematics import rotation_vector
from .config import AREA_HALF, BLOCK, CENTER, SPACING, DOWN, TABLE, TIP_OFFSET, OBSERVATION_TCP
from .geometry import slot

# 参考与实际运动的归一化尺度，单位 m、rad。
SCALE = np.array([.0018, .0018, .0026, .014, .014, .018])
FIELDS = (('slot_error', 2), ('height', 2), ('gap', 1), ('yaw', 2), ('tilt_yaw', 3),
          ('side_positions', 4), ('jaw', 1), ('wrench', 6), ('tracking', 3), ('base', 6), ('previous', 6))


# 每帧同一周期的动作、伺服接受量和运动响应。首帧之前用全零且 valid=0 填充。
FRAME_FIELDS = (('wrench', 6), ('tracking', 3), ('jaw', 1), ('action', 6),
                ('commanded', 6), ('executed', 6), ('ik_fraction', 1), ('valid', 1))
FRAME_SIZE = sum(n for _, n in FRAME_FIELDS)
CURRENT_FIELDS = FIELDS + (('guide', 10), ('initial_xy_gap', 5), ('fresh', 2),
                           ('vision_age', 2), ('confidence', 2))
ACTIONS = ('across', 'along', 'lift', 'pitch', 'yaw', 'compliance')
ACTION_SCALE = np.array([.0012, .00075, .0016, .012, .014, .00065])


def fields(history_steps):
    return CURRENT_FIELDS + (('interaction', FRAME_SIZE*history_steps),)


class ContactHistory:
    """每个控制周期仅更新一次。所有数据截至本次决策前。"""

    def __init__(self, s, steps, *, wrist=False):
        radii = np.abs(s.rotations[:, :2]) @ (np.asarray(BLOCK)/2)
        # 按预计推开距离及向通道转正时的外包络，保守估算两侧可用行程。
        travel = max(0., .0215-s.gap)
        end = s.centers[:, :2]-CENTER + np.outer([-travel, travel], s.axis[:2])
        aligned_radius = BLOCK[0]/2*np.abs(s.axis).sum()
        envelope = np.maximum(radii, aligned_radius)
        projected = AREA_HALF-np.abs(end)-envelope
        self.guide = ContactGuide(projected, self.margins(s), radii[:, 1]-aligned_radius)
        self.frames = deque([np.zeros(FRAME_SIZE)]*(steps-1), maxlen=steps)
        self.last = s
        self.wrist = wrist
        self.look = None
        self.reobserved = False
        self.view_wait = 0

    @staticmethod
    def margins(s):
        radii = np.abs(s.rotations[:, :2]) @ (np.asarray(BLOCK)/2)
        return (AREA_HALF-np.abs(s.centers[:, :2]-CENTER)-radii).min(axis=1)

    def _reobserve(self, s, estimate, now):
        """仅腕部模式允许一次主动复拍。每一段运动均经原伺服并消耗回合时间。"""
        g = self.guide
        if self.look is None:
            stuck = g.blocked_steps >= 5 or (g.retry and g.stalled >= 12)
            if self.view_wait or not stuck or not np.any(now-estimate.last_seen > .4):
                return None
            self.look = 'lift'
            g.push = False
        # 抬离侧块，回正后再横移，限制请求以免转动工具时扫过入口。
        turn = np.clip(rotation_vector(np.eye(3), s.rotation), -.012, .012)
        dz = np.clip(.061-s.tip[2], -.0015, .0015)
        if self.look == 'lift':
            if s.tip[2] < .060 or np.linalg.norm(turn) > .003:
                return np.r_[0., 0., dz, turn]
            self.look = 'capture'
        if self.look == 'capture':
            error = np.asarray(OBSERVATION_TCP[:2])-s.tcp[:2]
            if np.linalg.norm(error) <= .0006:
                self.view_wait += 1
            if not self.view_wait or (not estimate.visible.all() and self.view_wait < 8):
                return np.r_[error-(s.reference-s.tcp)[:2], dz, turn]
            self.reobserved = bool(estimate.visible.all())
            self.look = 'return'
            g.opened = s.gap >= .0206
            g.initial_gap = g.last_gap = g.best_gap = s.gap
            g.blocked_steps = g.stalled = 0
            g.trim = g.moment = 0.
        error = CENTER-s.tcp[:2]
        if np.linalg.norm(error) > .0006:
            return np.r_[error-(s.reference-s.tcp)[:2], dz, turn]
        self.look = None
        return None

    def observe(self, s, action, estimate, now, command, fraction):
        g = self.guide
        margins = self.margins(s)
        look_motion = self._reobserve(s, estimate, now) if self.wrist else None
        s.base = g.update(s, margins) if look_motion is None else look_motion
        current = s.encode(action)
        motion = np.r_[s.tcp-self.last.tcp, rotation_vector(s.tool, self.last.tool)]
        self.last = s
        self.frames.append(np.r_[current[15:24], current[14], action, command/SCALE,
                                 motion/SCALE, fraction, 1.])
        initial_xy = estimate.initial[:, :2]-CENTER-[[-SPACING/2, 0.], [SPACING/2, 0.]]
        state = np.r_[g.direction, g.push, g.opened, g.trim/.001, g.moment/.01,
                      g.stalled/14, g.retry, g.retract, margins/.002, initial_xy.ravel()/.005,
                      (estimate.initial_gap-.02)/.005, estimate.visible,
                      (now-estimate.last_seen)/4., estimate.confidence]
        return np.clip(np.concatenate([current, state, *self.frames]), -3., 3.).astype(np.float32)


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


def decode(action, sensors):
    """通道坐标下调整运动和横向柔顺性。力越大，最后一维调节的退让量越大。"""
    axis = sensors.axis
    tangent = np.array([-axis[1], axis[0], 0.])
    # 接近入口时允许充分修正，离开接触区及近桌稳定阶段降低小动作增益。
    height = sensors.tip[2]
    contact = np.clip(min((.047-height)/.005, height/.008), .08, 1.)
    gain = (.22+.78*np.abs(action))*np.maximum(contact, np.abs(action))
    across, along, lift, pitch, yaw, compliance = ACTION_SCALE*action*gain
    load = np.clip((sensors.tool @ sensors.wrench[:3]) @ axis / .5, -1., 1.)
    delta = (across-compliance*load)*axis + along*tangent
    delta[2] += lift
    turn = pitch*tangent
    turn[2] += yaw
    return np.r_[delta, turn]
