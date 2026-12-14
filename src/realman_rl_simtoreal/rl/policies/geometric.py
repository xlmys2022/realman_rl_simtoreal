"""2026 年几何残差视觉 PPO 的兼容实现，仅供旧模型加载。

沿用 geometric_full_seed112930_r2 的源码快照。可选参数的默认值对应
geometric_full_seed1129_r1。该策略不属于真机部署支持的纯 PPO 策略。
"""
import torch

from ...tasks.grasp.policy_io import JAW_WIDTH_SCALE_M
from .vision import VisualReachGraspNetworks, VisualReachGraspPPOPolicy


def visual_grasp_prior(obs, *, initial_width_m, grasp_offset_z_m, lift_height_m, action_scale_m, max_delta_m,
                       lateral_tolerance_m=.00085, height_tolerance_m=.00042, grip_confidence_min=.70,
                       gripper_still_speed_m_s=None):
    """用策略已有的相机和本体字段构造残差 PPO 的初始连续控制均值。"""
    offset = .01 * torch.sinh(obs[..., 6:9].clamp(-10, 10))
    goal_error = .01 * torch.sinh(obs[..., 9:12].clamp(-10, 10))
    reference_error = .01 * obs[..., 25:28]
    approach = torch.cat((offset[..., :2], offset[..., 2:3] + grasp_offset_z_m), dim=-1)
    fresh = (obs[..., 22:23] > .35) & (obs[..., 23:24] <= 1.)
    was_closing = obs[..., 20:21] * JAW_WIDTH_SCALE_M < .012
    lateral = torch.linalg.vector_norm(approach[..., :2], dim=-1, keepdim=True)
    aligned = (lateral < lateral_tolerance_m) & (approach[..., 2:3].abs() < height_tolerance_m)
    closing = was_closing | (aligned & fresh)
    aperture = obs[..., 18:19] * JAW_WIDTH_SCALE_M
    pinched = (aperture >= .016) & (aperture <= .026)
    verified_grip = obs[..., 21:22] > grip_confidence_min
    if gripper_still_speed_m_s is not None:
        verified_grip = verified_grip & ((.04 * obs[..., 19:20]).abs() < gripper_still_speed_m_s)
    # 由夹距速度和视觉夹持置信度确认起升。离台后用持续可见的高度及实际夹距维持该阶段。
    rising = was_closing & pinched & (verified_grip | (goal_error[..., 2:3] < lift_height_m - .002))
    z_error = goal_error[..., 2:3] + .00055
    z_step = torch.where(z_error.abs() < .00022, 0., z_error - reference_error[..., 2:3])
    # 有夹持时只沿 Base Z 抬升，避免追随遮挡造成的平面误差而侧向拖拽方块。
    lift = torch.cat((torch.zeros_like(approach[..., :2]), torch.where(rising, z_step, 0.)), dim=-1)
    desired = torch.where(closing, lift, approach - reference_error)
    length = torch.linalg.vector_norm(desired, dim=-1, keepdim=True)
    move = desired * (max_delta_m / length.clamp(min=max_delta_m)) / action_scale_m
    move = torch.where(fresh, move, 0.)
    jaw = torch.where(closing, -1., 2 * initial_width_m / JAW_WIDTH_SCALE_M - 1.)
    return torch.cat((move, jaw), dim=-1), closing, fresh


class GeometricVisualGraspNetworks(VisualReachGraspNetworks):
    """以几何反馈为均值起点，用同一 PPO 动作分布学习有界残差。"""

    def __init__(self, feature_dim, raw_dim, feedback):
        super().__init__(feature_dim, raw_dim)
        self.feedback = dict(feedback)

    def forward_actor(self, features):
        nominal, closing, fresh = visual_grasp_prior(features[..., 12:], **self.feedback)
        residual = torch.tanh(super().forward_actor(features))
        xy = residual[..., :2] * torch.where(closing, .0015, .014)
        z = residual[..., 2:3] * .014
        motion = torch.where(fresh, torch.cat((xy, z), dim=-1), 0.)
        jaw = residual[..., 3:] * torch.where(closing, .055, .18)
        return nominal + torch.cat((motion, jaw), dim=-1)


class GeometricVisualGraspPPOPolicy(VisualReachGraspPPOPolicy):
    """采用视觉几何先验的可训练 PPO 策略，沿用原视觉观测和 Critic。"""

    def __init__(self, *args, feedback, **kwargs):
        self.feedback = dict(feedback)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        if self.action_space.shape != (4,) or self.observation_space.shape != (29,):
            raise ValueError('Geometric visual PPO requires the 29-field position contract')
        self.mlp_extractor = GeometricVisualGraspNetworks(self.features_dim, 29, self.feedback).to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        layers = self.mlp_extractor.policy_net
        for last in (layers['arm'][-1], layers['jaw'][-1]):
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(), feedback=self.feedback)


# 新保存的 SB3 模型也使用原有的可导入类名。
GeometricVisualGraspNetworks.__module__ = 'realman_rl_simtoreal.rl.vision_policy'
GeometricVisualGraspPPOPolicy.__module__ = 'realman_rl_simtoreal.rl.vision_policy'
