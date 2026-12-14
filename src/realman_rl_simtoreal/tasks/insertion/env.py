"""真实接触预夹持、传统规控与六维残差位姿动作。"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ...robot.control.insertion import combine
from ...simulation.motion.cartesian_controller import CartesianController
from ...simulation.runtime.insertion import InsertionRuntime
from .config import (
    CENTER, DOWN, PEG, START_HEIGHT, TABLE, TIP_OFFSET, InsertionConfig,
)
from .geometry import LEVELS, physical_status, sample_sides
from .policy_io import CONTACT_FIELDS, FIELDS, ContactHistory, Sensors, decode
from .reward import reward
from .uncertainty import sample_conditions


class InsertionEnv(gym.Env):
    def __init__(self, level=1, cache=False, config=None, *, focus_contact=False):
        self.config = config or InsertionConfig()
        self.cache = cache
        self.focus_contact = focus_contact
        self.next_difficulty = self.config.uncertainty
        self.set_level(level)
        self.robot = InsertionRuntime(self.config, (*CENTER, TABLE+TIP_OFFSET+START_HEIGHT), DOWN)
        self.action_space = spaces.Box(-1., 1., (6,), dtype=np.float32)
        fields = FIELDS if self.next_difficulty is None else CONTACT_FIELDS
        self.observation_space = spaces.Box(-3., 3., (sum(n for _, n in fields),), dtype=np.float32)
        self.hold_ticks = round(self.config.hold_seconds/self.robot.dt)

    def set_level(self, level):
        if not 0 <= level < len(LEVELS):
            raise ValueError('Unknown insertion level')
        self.next_level = level

    def set_difficulty(self, difficulty):
        if difficulty not in range(5) or self.config.uncertainty is None:
            raise ValueError('Invalid difficulty')
        self.next_difficulty = difficulty

    def read_sensors(self):
        r = self.robot
        tcp, tool = r.tcp_pose()
        ids = self.side_ids
        # 坐标系随腕部转动，扣除初始静载的重力分量，工具 +Z 向下。
        tare = tool.T @ DOWN @ r.tare[:3]
        wrench = r.wrench - np.r_[tare, r.tare[3:]]
        centers = r.data.xpos[ids].copy()
        rotations = r.data.xmat[ids].reshape(2, 3, 3).copy()
        if self.conditions:
            self.conditions.measure(centers, rotations)
        measured = Sensors(tcp, tool, self.servo.reference, r.gripper.get_width(), wrench, centers, rotations)
        r.update_probe(measured, TIP_OFFSET-PEG[2]/2)
        return measured

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.level = self.next_level
        self.initial = sample_sides(self.np_random, self.level)
        # 仅训练时一半回合优先采样近距离布置，仍满足原 S5 范围和边界。
        if self.focus_contact and self.level == 5 and self.np_random.random() < .5:
            while self.initial[1, 0]-self.initial[0, 0] > .059:
                self.initial = sample_sides(self.np_random, self.level)
        r = self.robot
        self.side_ids = [r.model.body(name+'_object').id for name in ('left', 'right')]
        self.difficulty = self.next_difficulty
        self.conditions = None
        if self.difficulty is not None:
            # 随机流与几何分离，同一种子在不同难度具有相同的初始布置。
            rng = np.random.default_rng(self.np_random.integers(2**63))
            self.conditions = sample_conditions(rng, self.difficulty)
        r.prepare(self.initial, cache=self.cache, conditions=self.conditions, tip_offset=TIP_OFFSET)
        # 仅物理监督使用初始夹持变换，策略始终使用名义值。
        tcp, tool = r.tcp_pose()
        self._grasp = tool.T @ (r.data.qpos[12:15]-tcp)
        self.servo = CartesianController(r, r.tcp_pose()[1])
        self.sensors = self.read_sensors()
        self.steps = self.held = self.lost = 0
        self.done = False
        self.previous = np.zeros(6)
        self.history = ContactHistory(self.sensors) if self.conditions else None
        return self._observation(), dict(level=self.level, gap=self.sensors.gap)

    def _observation(self):
        if self.history:
            return self.history.observe(self.sensors, self.previous)
        return self.sensors.encode(self.previous)

    def step(self, action):
        if self.done:
            raise RuntimeError('Call reset after episode')
        if np.shape(action) != (6,) or not np.isfinite(action).all():
            raise ValueError('Expected six finite residuals')
        action = np.clip(np.asarray(action, dtype=float), -1., 1.)
        before, r = self.sensors, self.robot
        delta, turn = combine(before.base, decode(action, before.tip[2], self.history is not None), before.offset)
        self.servo.execute(delta, r.width, delta_rotation=turn)
        self.sensors = self.read_sensors()
        self.steps += 1
        margin, valid, depth = physical_status(r.poses, r.velocities, r.gripped)
        # 任一物理步越界都判失败，稳定保持从最近一个不合格物理步之后重新累计。
        invalid = np.flatnonzero(~valid)
        self.held = len(valid)-1-invalid[-1] if invalid.size else self.held+len(valid)
        # 连续失夹可横跨两个控制周期，不能因为最后一帧重新接触而漏计。
        contacts = np.flatnonzero(r.gripped)
        longest = max(self.lost+(contacts[0] if contacts.size else len(valid)),
                      np.diff(contacts).max(initial=0)-1)
        self.lost = len(valid)-1-contacts[-1] if contacts.size else longest
        reason = r.failure
        if margin.min() < 0:
            reason = 'out_of_bounds'
        elif longest >= round(.1/r.dt) or np.linalg.norm(
                r.data.qpos[12:15]-self.sensors.tcp-self.sensors.tool @ self._grasp) > .004:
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
        if self.history:
            info['difficulty'] = self.difficulty
        return self._observation(), value, self.done and reason != 'time_limit', reason == 'time_limit', info
