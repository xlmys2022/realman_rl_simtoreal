"""从腕部初始观察位开始的部分可观测插入任务。"""
from dataclasses import replace

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ...robot.control.insertion import combine
from ...robot.control.kinematics import rotation_vector
from ...simulation.motion.cartesian_controller import CartesianController
from ...simulation.runtime.insertion import InsertionRuntime
from .config import (
    DOWN, PEG, INSERTION_TCP, OBSERVATION_TCP, TIP_OFFSET, InsertionConfig,
)
from .geometry import LEVELS, physical_status, sample_sides
from .policy_io import ACTIONS, ContactHistory, Sensors, decode, fields
from .observation import SlotEstimate
from .reward import reward, potential
from .uncertainty import sample_conditions


class InsertionEnv(gym.Env):
    def __init__(self, level=1, cache=False, config=None, *, focus_contact=False):
        self.config = config or InsertionConfig()
        self.cache = cache
        self.focus_contact = focus_contact
        self.next_difficulty = self.config.uncertainty
        self.set_level(level)
        self.robot = InsertionRuntime(self.config, OBSERVATION_TCP, DOWN)
        self.action_space = spaces.Box(-1., 1., (len(ACTIONS),), dtype=np.float32)
        spec = fields(self.config.history_steps)
        self.observation_space = spaces.Box(-3., 3., (sum(n for _, n in spec),), dtype=np.float32)
        self.hold_ticks = round(self.config.hold_seconds/self.robot.dt)

    def set_level(self, level):
        if not 0 <= level < len(LEVELS):
            raise ValueError('Unknown insertion level')
        self.next_level = level

    def set_difficulty(self, difficulty):
        if difficulty not in range(5) or self.config.uncertainty is None:
            raise ValueError('Invalid difficulty')
        self.next_difficulty = difficulty

    def close(self):
        self.robot.camera.close()

    def _capture(self):
        camera = self.robot.camera
        return camera.capture(), camera.base_pose(), self.conditions.measure if self.conditions else None

    def read_sensors(self):
        r = self.robot
        tcp, tool = r.tcp_pose()
        tare = tool.T @ DOWN @ r.tare[:3]
        wrench = r.wrench - np.r_[tare, r.tare[3:]]
        return Sensors(tcp, tool, self.servo.reference.copy(), r.gripper.get_width(), wrench,
                       self.estimate.centers.copy(), self.estimate.rotations.copy())

    def _approach(self):
        """单次观察后实际执行无接触的固定移位，保留原插入阶段时间预算。"""
        r = self.robot
        r.update_probe(self.read_sensors(), TIP_OFFSET-PEG[2]/2)
        for step in range(1, 81):
            self.servo.execute(INSERTION_TCP-self.servo.reference, r.width)
            if r.failure or not r.gripped.all() or r.pushed:
                raise RuntimeError('Unstable observation approach')
            if np.linalg.norm(r.tcp_pose()[0]-INSERTION_TCP) < .0004:
                self.approach_steps = step
                return
        raise RuntimeError('Observation approach timed out')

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
        self.estimate = SlotEstimate(*self._capture())
        self._approach()
        self.estimate.visible[:] = False
        self.sensors = self.read_sensors()
        r.update_probe(self.sensors, TIP_OFFSET-PEG[2]/2)
        self._score = potential(r.poses[-1])
        self.steps = self.held = self.lost = 0
        self.done = False
        self.previous = np.zeros(len(ACTIONS))
        self.accepted = np.zeros(6)
        self.history = ContactHistory(self.sensors, self.config.history_steps,
                                      wrist=self.config.observation_mode == 'wrist_hsv')
        return self._observation(), dict(level=self.level, gap=self.sensors.gap)

    def _observation(self):
        return self.history.observe(self.sensors, self.previous, self.estimate,
                                    self.robot.data.time, self.accepted, self.servo.last_fraction)

    def step(self, action):
        if self.done:
            raise RuntimeError('Call reset after episode')
        if np.shape(action) != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Expected finite insertion actions')
        action = np.clip(np.asarray(action, dtype=float), -1., 1.)
        before, r = self.sensors, self.robot
        self.correction = decode(action, before) if not self.history.look else np.zeros(6)
        delta, turn = combine(before.base, self.correction, before.offset)
        orientation = self.servo.orientation.copy()
        self.servo.execute(delta, r.width, delta_rotation=turn)
        self.accepted = np.r_[self.servo.reference-before.reference,
                              rotation_vector(self.servo.orientation, orientation)]
        self.steps += 1
        current = self.read_sensors()
        self.estimate.propagate(before, current, self.history.guide)
        if self.history.wrist and self.steps % 4 == 0:
            self.estimate.observe(*self._capture())
        # 估计和控制消费同一份本体与力觉采样，避免同周期重复读取。
        self.sensors = replace(current, centers=self.estimate.centers.copy(),
                               rotations=self.estimate.rotations.copy())
        r.update_probe(self.sensors, TIP_OFFSET-PEG[2]/2)
        margin, valid, _ = physical_status(r.poses, r.velocities, r.gripped)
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
        score = potential(r.poses[-1])
        value = reward(score-self._score, self.sensors.wrench, margin.min(), action, self.previous, reason)
        self._score = score
        self.previous = action
        info = dict(is_success=reason == 'success', termination_reason=reason, level=self.level,
                    force_n=float(np.linalg.norm(self.sensors.wrench[:3])), ik_fraction=self.servo.last_fraction)
        if self.difficulty is not None:
            info['difficulty'] = self.difficulty
        return self._observation(), value, self.done and reason != 'time_limit', reason == 'time_limit', info
