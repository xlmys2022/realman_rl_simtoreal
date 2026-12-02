"""将训练好的目标条件 PPO Reach 接到固定俯视工位的 Base 坐标系。"""

import json
from pathlib import Path

import mujoco
import numpy as np

from ..paths import DEFAULT_SCENE, OUTPUTS
from ..simulation.motion.cartesian_request import limit_tcp_request, project_tcp_reference
from ..simulation.motion.kinematics import Kinematics
from ..utils.artifacts import file_sha256


DEFAULT_REACH_CHECKPOINT = OUTPUTS / 'reach/ppo/random_start_multi_20cm_seed2027_continue/final/model.zip'


class RealPPOReach:
    """用现有 Reach 观测变换生成三轴请求，夹爪保持观察位开口。"""

    def __init__(self, checkpoint, observation_tcp_base_m, cartesian_config):
        from ..rl.ppo import load_ppo

        self.checkpoint = Path(checkpoint).resolve()
        self.model, self.transform, saved = load_ppo(self.checkpoint)
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        environment = saved['environment']
        self.max_steps = environment['max_episode_steps']
        self.action_scale = environment['action_scale']
        self.target_radius = environment['target_radius']
        if (self.transform.observation_mode not in ('goal_relative_v2', 'goal_relative_v3')
                or saved.get('pure_rl') is not True or self.model.action_space.shape != (3,)
                or not np.all(self.model.action_space.low == -1.)
                or not np.all(self.model.action_space.high == 1.)
                or environment['control_period'] != cartesian_config.control_period
                or not 0 < self.action_scale <= .01 or type(self.max_steps) is not int or self.max_steps < 1
                or not .001 < self.target_radius):
            raise ValueError('真机 Reach 需要已训练的宽范围三轴目标条件 PPO 检查点')
        state = json.loads(self.checkpoint.with_name('state.json').read_text(encoding='utf-8'))
        if state.get('completed_update_stage') is not True or state.get('actual_timesteps') != self.model.num_timesteps:
            raise ValueError('Reach 检查点须来自已完成的训练更新')
        self.config = cartesian_config
        # 原环境和 RealMan Base 的 XYZ 同向。将固定观察位映射到 Reach 训练原点。
        home = Kinematics(mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE))).home_position
        self._observation_tcp = np.asarray(observation_tcp_base_m, dtype=float)
        self._source_offset = home - self._observation_tcp

    def check_target(self, target):
        distance = np.linalg.norm(target - self._observation_tcp)
        if not .002 < distance <= self.target_radius:
            raise ValueError('预夹取位须与默认观察位分离，且位于 Reach 检查点的目标半径内')

    def request(self, sample, target):
        """返回模型输出和限速后的 TCP 候选，实际下发由现场执行层决定。"""
        actual, reference = sample.tcp_base_m, sample.tcp_reference_base_m
        observation = self.transform.encode(dict(observation=np.r_[target - reference, reference - actual],
                                                 achieved_goal=actual + self._source_offset,
                                                 desired_goal=target + self._source_offset))
        action, _ = self.model.predict(observation, deterministic=True)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError('PPO Reach 动作须为有限的三轴增量')
        c = self.config
        delta = limit_tcp_request(action * self.action_scale, speed_limit_m_s=c.tcp_request_speed_limit_m_s,
                                  control_period_s=c.control_period)
        # Reach 的下界是现场计算的预夹取高度，Z 不进入夹持阶段的空间。
        _, candidate, _ = project_tcp_reference(reference, actual, delta, smoothing=c.cartesian_smoothing,
                                                max_lag_m=c.max_reference_lag,
                                                workspace_low_m=(-np.inf, -np.inf, target[2]),
                                                workspace_high_m=(np.inf, np.inf, np.inf))
        return action, candidate
