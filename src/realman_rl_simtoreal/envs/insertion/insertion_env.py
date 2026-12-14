"""真实接触预夹持、传统规控与六维残差位姿动作。"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ...control.insertion import combine
from ...simulation.motion.cartesian_controller import CartesianController
from ...simulation.runtime.insertion import InsertionRuntime
from ...tasks.insertion.config import (
    CENTER, DOWN, START_HEIGHT, TABLE, TIP_OFFSET, InsertionConfig,
)
from ...tasks.insertion.geometry import LEVELS, physical_status, sample_sides
from ...tasks.insertion.policy_io import FIELDS, Sensors, decode
from ...tasks.insertion.reward import reward


class InsertionEnv(gym.Env):
    def __init__(self, level=1, cache=False, config=None):
        self.config = config or InsertionConfig()
        self.cache = cache
        self.set_level(level)
        self.robot = InsertionRuntime(self.config, (*CENTER, TABLE+TIP_OFFSET+START_HEIGHT), DOWN)
        self.action_space = spaces.Box(-1., 1., (6,), dtype=np.float32)
        self.observation_space = spaces.Box(-3., 3., (sum(n for _, n in FIELDS),), dtype=np.float32)
        self.hold_ticks = round(self.config.hold_seconds/self.robot.dt)

    def set_level(self, level):
        if not 0 <= level < len(LEVELS):
            raise ValueError('Unknown insertion level')
        self.next_level = level

    def read_sensors(self):
        r = self.robot
        tcp, tool = r.tcp_pose()
        ids = self.side_ids
        # 坐标系随腕部转动，扣除初始静载的重力分量，工具 +Z 向下。
        tare = tool.T @ DOWN @ r.tare[:3]
        wrench = r.wrench - np.r_[tare, r.tare[3:]]
        return Sensors(tcp, tool, self.servo.reference, r.gripper.get_width(), wrench,
                       r.data.xpos[ids].copy(), r.data.xmat[ids].reshape(2, 3, 3).copy())

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.level = self.next_level
        self.initial = sample_sides(self.np_random, self.level)
        r = self.robot
        self.side_ids = [r.model.body(name+'_object').id for name in ('left', 'right')]
        r.prepare(self.initial, cache=self.cache)
        self.servo = CartesianController(r, r.tcp_pose()[1])
        self.sensors = self.read_sensors()
        self.steps = self.held = self.lost = 0
        self.done = False
        self.previous = np.zeros(6)
        return self.sensors.encode(self.previous), dict(level=self.level, gap=self.sensors.gap)

    def step(self, action):
        if self.done:
            raise RuntimeError('Call reset after episode')
        if np.shape(action) != (6,) or not np.isfinite(action).all():
            raise ValueError('Expected six finite residuals')
        action = np.clip(np.asarray(action, dtype=float), -1., 1.)
        before, r = self.sensors, self.robot
        delta, turn = combine(before.base, decode(action, before.tip[2]), before.offset)
        self.servo.execute(delta, r.width, delta_rotation=turn)
        self.sensors = self.read_sensors()
        self.steps += 1
        margin, valid, depth = physical_status(r.poses, r.velocities, r.gripped)
        # 任一物理步越界都判失败，稳定保持从最近一个不合格物理步之后重新累计。
        invalid = np.flatnonzero(~valid)
        self.held = len(valid)-1-invalid[-1] if invalid.size else self.held+len(valid)
        self.lost = self.lost+len(valid) if not r.gripped.any() else 0
        reason = r.failure
        if margin.min() < 0:
            reason = 'out_of_bounds'
        elif self.lost >= round(.1/r.dt) or np.linalg.norm(
                r.data.qpos[12:15]-self.sensors.tcp-self.sensors.tool[:, 2]*(TIP_OFFSET-.035)) > .004:
            reason = 'dropped'
        elif not reason and self.held >= self.hold_ticks:
            reason = 'success'
        elif not reason and self.steps >= self.config.max_steps:
            reason = 'time_limit'
        self.done = bool(reason)
        value = reward(before, self.sensors, margin.min(), action, self.previous, reason)
        self.previous = action
        info = dict(is_success=reason == 'success', termination_reason=reason, level=self.level,
                    depth_m=float(depth), margin_m=float(margin.min()), pushed=r.pushed,
                    force_n=float(np.linalg.norm(self.sensors.wrench[:3])), ik_fraction=self.servo.last_fraction)
        return self.sensors.encode(action), value, self.done and reason != 'time_limit', reason == 'time_limit', info
