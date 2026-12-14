"""早期关节空间 PPO 的网络类。保留原模块路径供 SB3 checkpoint 反序列化。"""

import numpy as np
import torch
from stable_baselines3.common.distributions import StateDependentNoiseDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class CorrelatedPositionNoise(StateDependentNoiseDistribution):
    """在 SB3 持续探索噪声上施加可逆的七维线性变换。

    base 提供 gSDE 的原取样机制，transform 为满秩 7×7 矩阵，log_std 为原对数标准差。
    proba_distribution、log_prob 和 entropy 使用变换后的完整协方差。
    """
    def __init__(self,base,transform,log_std):
        super().__init__(base.action_dim,full_std=base.full_std,use_expln=base.use_expln,
                         squash_output=False,learn_features=False,epsilon=0.)
        self.latent_sde_dim=base.latent_sde_dim
        matrix=np.asarray(transform,dtype=np.float32)
        if matrix.shape!=(7,7) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1e-12:
            raise ValueError('A finite invertible seven-action exploration transform is required')
        self.transform=torch.as_tensor(matrix)
        self.sample_weights(log_std)

    def proba_distribution(self,mean_actions,log_std,latent_sde):
        super().proba_distribution(mean_actions,log_std,latent_sde)
        matrix=self.transform.to(mean_actions.device)
        # 线性变换同时作用于采样与打分，协方差按 AΣAᵀ 变换。
        covariance=(matrix*self.distribution.variance.unsqueeze(-2))@matrix.T
        self.distribution=torch.distributions.MultivariateNormal(mean_actions,covariance_matrix=covariance)
        return self

    def get_noise(self,latent_sde):
        noise=super().get_noise(latent_sde)
        return noise@self.transform.to(noise.device).T

    def log_prob(self,actions,gaussian_actions=None):return self.distribution.log_prob(actions)

    def entropy(self):return self.distribution.entropy()


class SmoothJointPolicy(ActorCriticPolicy):
    """预测六轴绝对位置（度）与夹爪归一化开口。

    exploration_transform 定义相关噪声的坐标变换，action_anchor 为可选动作均值锚点。
    Actor 使用 MLP 预测动作，Critic 保留独立价值网络。持续噪声的固定单位范数输入
    让接触抖动不再调制同一噪声刷新区间的采样偏移。
    """
    def __init__(self,*args,exploration_transform=None,action_anchor=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.exploration_transform=exploration_transform
        self.has_affine_action_mean=action_anchor is not None
        if exploration_transform is not None:
            if not isinstance(self.action_dist,StateDependentNoiseDistribution):
                raise ValueError('Correlated exploration requires the SDE sampler')
            self.action_dist=CorrelatedPositionNoise(self.action_dist,exploration_transform,self.log_std)
        if action_anchor is not None:
            anchor=np.asarray(action_anchor,dtype=np.float32)
            if anchor.shape!=(7,) or not np.isfinite(anchor).all() or exploration_transform is None:
                raise ValueError('Affine action means require a finite anchor and a full-rank transform')
            self.register_buffer('action_anchor',torch.as_tensor(anchor))
            self.register_buffer('action_mean_transform',torch.as_tensor(np.asarray(exploration_transform,dtype=np.float32)))

    def _get_constructor_parameters(self):
        result=super()._get_constructor_parameters()
        result['exploration_transform']=self.exploration_transform
        result['action_anchor']=self.action_anchor.detach().cpu().tolist() if self.has_affine_action_mean else None
        return result

    def _get_action_dist_from_latent(self,latent_pi):
        if isinstance(self.action_dist,StateDependentNoiseDistribution):
            mean=self.action_net(latent_pi)
            if self.has_affine_action_mean:mean=self.action_anchor+mean@self.action_mean_transform.T
            stable=torch.ones_like(latent_pi)/(latent_pi.shape[-1]**.5)
            return self.action_dist.proba_distribution(mean,self.log_std,stable)
        return super()._get_action_dist_from_latent(latent_pi)


# 新保存的 SB3 模型也使用原有的可导入类名。
CorrelatedPositionNoise.__module__ = 'realman_rl_simtoreal.rl.ppo_tabletop'
SmoothJointPolicy.__module__ = 'realman_rl_simtoreal.rl.ppo_tabletop'
