"""SB3 PPO、Lift 臂爪分支和 Insertion 时序特征。"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn
from torch.distributions import Normal

from . import DEFAULT_CALIBRATION, TABLETOP_SCENE, file_sha256
from .control import CONTACT_MEASUREMENT, startup_contract
from .insertion import FRAME_SIZE, InsertionConfig, InsertionEnv, contract
from .lift import LiftConfig, LiftEnv, REWARD, VISION_OBSERVATION_FIELDS
from .reach import ReachEnv


class VisualCartesianGoalFeatures(BaseFeaturesExtractor):
    """把当前观测映射为 Reach 臂分支和抓取网络使用的特征。

    source_home 为源 Reach 原点（m），observation_anchor 为接管时的基座系位置（m）。
    grasp_offset_z 和 approach_clearance 以 m 计。forward 保留原始观测并附加目标特征。
    """

    def __init__(
        self,
        observation_space,
        *,
        source_home,
        observation_anchor,
        grasp_offset_z=0.003,
        approach_clearance=0.05,
        approach_xy_scale=0.015,
        initial_gate_weight=80.0,
        initial_gate_bias=-40.0,
        visual_xy_deadband=0.001,
        visual_z_deadband=0.0005,
    ):
        if not (0 <= visual_xy_deadband <= 0.002 and 0 <= visual_z_deadband <= 0.001):
            raise ValueError("Invalid visual precision deadband")
        self.visual_xy_deadband = visual_xy_deadband
        self.visual_z_deadband = visual_z_deadband
        if observation_space.shape != (29,):
            raise ValueError('Reach transfer requires the 29-field position observation')
        home = np.asarray(source_home, dtype=float)
        anchor = np.asarray(observation_anchor, dtype=float)
        if home.shape != (3,) or anchor.shape != (3,) or not np.isfinite([home, anchor]).all():
            raise ValueError('Finite three-dimensional frame anchors are required')
        if not (
            0 <= grasp_offset_z <= 0.02
            and 0 <= approach_clearance <= 0.1
            and 0 < approach_xy_scale <= 0.1
            and np.isfinite([initial_gate_weight, initial_gate_bias]).all()
        ):
            raise ValueError('Invalid Cartesian goal geometry')
        super().__init__(observation_space, 41)
        self.register_buffer('source_home', torch.tensor(home, dtype=torch.float32))
        self.register_buffer('observation_anchor', torch.tensor(anchor, dtype=torch.float32))
        self.grasp_offset_z = grasp_offset_z
        self.approach_clearance = approach_clearance
        self.approach_xy_scale = approach_xy_scale
        self.initial_gate_weight = initial_gate_weight
        self.initial_gate_bias = initial_gate_bias
        self.grip_gate = nn.Linear(1, 1)
        self.initialize_lift_gate()

    def initialize_lift_gate(self):
        with torch.no_grad():
            self.grip_gate.weight.fill_(self.initial_gate_weight)
            self.grip_gate.bias.fill_(self.initial_gate_bias)

    def forward(self, obs):
        tcp = obs[..., :3] * 0.5
        object_offset = torch.sinh(obs[..., 6:9].clamp(-10, 10)) * 0.01
        goal_offset = torch.sinh(obs[..., 9:12].clamp(-10, 10)) * 0.01
        tracking = obs[..., 25:28] * 0.01
        # The grasp confidence combines visual enclosure with measured gripper support.
        grip = torch.sigmoid(self.grip_gate(obs[..., 21:22]))
        lateral = torch.linalg.vector_norm(object_offset[..., :2], dim=-1, keepdim=True)
        clearance = self.approach_clearance * (1 - torch.exp(-(lateral / self.approach_xy_scale).square()))
        approach = torch.cat(
            [object_offset[..., :2], object_offset[..., 2:3] + self.grasp_offset_z + clearance], dim=-1
        )
        precise = (torch.linalg.vector_norm(goal_offset[..., :2], dim=-1, keepdim=True) < self.visual_xy_deadband) & (
            goal_offset[..., 2:3].abs() < self.visual_z_deadband
        )
        goal_offset = torch.where(precise, tracking, goal_offset)
        # Once grasped, use camera object-height error. A fixed TCP height
        # cannot compensate for different grasp insertion depths or slip.
        offset = (1 - grip) * approach + grip * goal_offset
        achieved = self.source_home + tcp - self.observation_anchor
        desired = achieved + offset
        relative = torch.asinh(torch.cat([offset - tracking, tracking], dim=-1) / 0.001)
        return torch.cat([achieved, desired, relative, obs], dim=-1)


class VisualReachGraspNetworks(nn.Module):
    """从 feature_dim 维编码提取臂与夹爪特征，Critic 使用独立的原始观测分支。"""

    def __init__(self, feature_dim, raw_dim):
        super().__init__()
        self.latent_dim_pi = 4
        self.latent_dim_vf = 128
        self.policy_net = nn.ModuleDict(
            dict(
                arm=nn.Sequential(nn.Linear(12, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 3)),
                jaw=nn.Sequential(nn.Linear(raw_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)),
            )
        )
        self.value_net = nn.Sequential(nn.Linear(feature_dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())

    def forward_actor(self, features):
        tracking = torch.sinh(features[..., 9:12]) * 0.001
        hold = torch.cat(
            [features[..., :3], features[..., :3] + tracking, torch.zeros_like(tracking), features[..., 9:12]], dim=-1
        )
        # Shared learned network, evaluated relative to its no-error response.
        # This removes inherited drift and anchors "hold reference" at zero,
        # without a task action override, scripted phase or joint target.
        arm = self.policy_net['arm'](features[..., :12]) - self.policy_net['arm'](hold)
        return torch.cat([arm, self.policy_net['jaw'](features[..., 12:])], dim=-1)

    def forward_critic(self, features):
        return self.value_net(features)

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class VisualReachGraspPPOPolicy(ActorCriticPolicy):
    """独立的 XYZ 和夹距分支。探索标准差随观测到的物块距离变化。"""

    def __init__(
        self,
        *args,
        exploration_distance=0.04,
        motion_std_floor=0.03,
        jaw_std_floor=0.2,
        jaw_exploration_distance=0.01,
        **kwargs,
    ):
        self.exploration_distance = exploration_distance
        self.motion_std_floor = motion_std_floor
        self.jaw_std_floor = jaw_std_floor
        self.jaw_exploration_distance = jaw_exploration_distance
        self._distribution_observation = None
        kwargs["features_extractor_class"] = VisualCartesianGoalFeatures
        super().__init__(*args, net_arch=[], **kwargs)

    def _build_mlp_extractor(self):
        if self.action_space.shape != (4,) or self.observation_space.shape != (29,):
            raise ValueError('Visual Reach/grasp supports the camera-only 29-field position contract')
        self.mlp_extractor = VisualReachGraspNetworks(self.features_dim, 29).to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Identity()
        self.features_extractor.initialize_lift_gate()
        # Rebuild after replacing the unused SB3 projection with the branch means.
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def forward(self, obs, deterministic=False):
        self._distribution_observation = obs
        return super().forward(obs, deterministic)

    def get_distribution(self, obs):
        self._distribution_observation = obs
        return super().get_distribution(obs)

    def evaluate_actions(self, obs, actions):
        self._distribution_observation = obs
        return super().evaluate_actions(obs, actions)

    def _get_action_dist_from_latent(self, latent_pi):
        distribution = super()._get_action_dist_from_latent(latent_pi)
        obs = self._distribution_observation
        if obs is None:
            raise RuntimeError('An observation is required for Cartesian exploration')
        offset = torch.sinh(obs[..., 6:9].clamp(-10, 10)) * 0.01
        distance = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        fraction = (distance / self.exploration_distance).clamp(0, 1)
        motion = fraction.clamp_min(self.motion_std_floor)
        jaw_fraction = (distance / self.jaw_exploration_distance).clamp(0, 1)
        jaw = self.jaw_std_floor + (1 - self.jaw_std_floor) * jaw_fraction
        motion_axes = motion.expand(-1, self.action_space.shape[0] - 1)
        scales = torch.cat([motion_axes, jaw], dim=-1)
        distribution.distribution = Normal(distribution.distribution.mean, distribution.distribution.stddev * scales)
        return distribution


class ContactFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space, history_steps):
        current = observation_space.shape[0] - FRAME_SIZE * history_steps
        super().__init__(observation_space, features_dim=current + 48)
        self.current = current
        self.temporal = nn.Sequential(
            nn.Conv1d(FRAME_SIZE, 24, 3),
            nn.Tanh(),
            nn.Conv1d(24, 24, 2),
            nn.Tanh(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(96, 48),
            nn.Tanh(),
        )

    def forward(self, observations):
        window = observations[:, self.current :].reshape(len(observations), -1, FRAME_SIZE)
        features = self.temporal(window.transpose(1, 2))
        return torch.cat([observations[:, : self.current], features], dim=1)


def make_env(task, environment, *, training=False, level=5):
    if task == 'reach':
        return ReachEnv(environment)
    if task == 'lift':
        return LiftEnv(LiftConfig(**environment))
    if task != 'insertion':
        raise ValueError(task)
    cfg = InsertionConfig(**environment)
    return InsertionEnv(level=level, config=cfg, focus_contact=training)


def lift_kwargs(features, std):
    return dict(
        features_extractor_class=VisualCartesianGoalFeatures,
        features_extractor_kwargs=features,
        log_std_init=math.log(std),
    )


def insertion_kwargs(history_steps, std):
    return dict(
        features_extractor_class=ContactFeatures,
        features_extractor_kwargs=dict(history_steps=history_steps),
        net_arch=dict(pi=[64, 64], vf=[128, 128]),
        log_std_init=math.log(std),
    )


def optimizer_steps(model):
    return max((int(s['step'].item()) for s in model.policy.optimizer.state.values() if 'step' in s), default=0)


# 仅用于已交付的三个原始 SB3 文件。新权重无需任何类路径替换。
ORIGINAL = {
    'reach': '2c2c7427539a3aff836982363a4db6a97b1c1fdd96df37bb987bf474b9aea051',
    'lift': 'b6040cdc743306329d552164b8263dac1af57b4ceaa9d2cab64dc4fe9a2d205e',
    'insertion': '6fba4eefbbf0670598b7bf175cbd791927f8b4105d5dacdd01414c5243e6e7c0',
}


def load_model(path, task):
    """只加载可信的正式模型及本项目新训练的完整 PPO 更新。"""
    path = Path(path)
    c = json.loads(path.with_name('config.json').read_text())
    state = json.loads(path.with_name('state.json').read_text())
    if c.get('task') != task or state['config_sha256'] != file_sha256(path.with_name('config.json')):
        raise ValueError("Checkpoint task or configuration changed")
    if task == 'insertion' and c['contract'] != contract(InsertionConfig(**c['environment'])):
        raise ValueError("Insertion geometry or controller changed. Use --base or a matching checkpoint.")
    digest = file_sha256(path)
    original = digest == ORIGINAL[task]
    custom = {}
    if original:
        if task == 'lift':
            custom = dict(
                policy_class=VisualReachGraspPPOPolicy,
                policy_kwargs=lift_kwargs(c['cartesian_goal_features'], c['std']),
            )
        if task == 'insertion':
            custom['policy_kwargs'] = insertion_kwargs(c['environment']['history_steps'], 0.105)
    elif state.get('sha256') != digest:
        raise ValueError("Unknown or mismatched PPO checkpoint")
    if not state.get('completed_update', state.get('completed_update_stage')):
        raise ValueError("Incomplete PPO update")
    torch.set_num_threads(1)
    model = PPO.load(path, device='cpu', custom_objects=custom)
    if (
        model.num_timesteps != state.get('timesteps', state.get('actual_timesteps'))
        or optimizer_steps(model) != state['optimizer_steps']
    ):
        raise ValueError("PPO counters do not match checkpoint")
    env = c['environment']
    if task == 'reach':
        if (
            model.reach_observation_mode != 'goal_relative_v3'
            or model.reach_reward_configuration
            != dict(mode='reach_progress_v1', parameters=env['reward_progress_parameters'])
            or model.policy.features_extractor.features_dim != 12
        ):
            raise ValueError('Wrong Reach observation or reward')
    elif task == 'lift':
        if (
            not isinstance(model.policy, VisualReachGraspPPOPolicy)
            or model.observation_space.shape != (29,)
            or c['startup_contract'] != startup_contract()
            or c['contact_measurement'] != CONTACT_MEASUREMENT
            or c['vision_contract']['calibration_sha256'] != file_sha256(DEFAULT_CALIBRATION)
            or c['scene_sha256'] != file_sha256(TABLETOP_SCENE)
            or c['observation_fields'] != [list(x) for x in VISION_OBSERVATION_FIELDS]
            or c['reward'] != REWARD
        ):
            raise ValueError('Wrong Lift checkpoint, calibration, scene or input fields')
    elif task == 'insertion' and not isinstance(model.policy.features_extractor, ContactFeatures):
        raise ValueError("Unexpected Insertion feature extractor")
    space = model.action_space
    if (
        space.shape != ({'reach': 3, 'lift': 4, 'insertion': 6}[task],)
        or not np.all(space.low == -1)
        or not np.all(space.high == 1)
    ):
        raise ValueError("Unexpected policy actions")
    return model, c


def deterministic_action(model, observation):

    policy = model.policy
    tensor, _ = policy.obs_to_tensor(observation)
    with torch.no_grad():
        action = policy.get_distribution(tensor).get_actions(deterministic=True)
    return action.cpu().numpy().reshape(model.action_space.shape)
