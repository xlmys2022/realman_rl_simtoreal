"""在 Gymnasium 边界变换 Reach 观测，保留米制目标与原奖励接口。"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ...tasks.reach.observation import ReachTransform


class ScaledReachObservation(gym.ObservationWrapper):
    """在 Gymnasium 边界编码策略输入，保留原始目标和奖励计算接口。"""
    def __init__(self, env, transform=None):
        super().__init__(env)
        self.transform = ReachTransform.from_env(env.unwrapped) if transform is None else transform
        if self.transform.config != ReachTransform.from_env(env.unwrapped).config:
            raise ValueError('Observation transform does not match environment mode/home/units/control period')
        self.observation_space = spaces.Dict({k: spaces.Box(-np.inf, np.inf, shape=v.shape,
                                                            dtype=self.transform.config['output_dtype'][k])
                                              for k, v in env.observation_space.spaces.items()})

    def observation(self, observation):
        return self.transform.encode(observation)

    def compute_reward(self, achieved_goal, desired_goal, info):
        # The GoalEnv keys deliberately retain metres; never feed normalized
        # physical positions into the original environment's reward/FK/IK.
        return self.env.unwrapped.compute_reward(achieved_goal, desired_goal, info)
