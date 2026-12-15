"""只处理当前决策之前的固定长度交互序列，跨回合无需维护隐状态。"""
from torch import cat, nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from ...tasks.insertion.policy_io import FRAME_SIZE


class ContactFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space, history_steps):
        current = observation_space.shape[0] - FRAME_SIZE*history_steps
        super().__init__(observation_space, features_dim=current+48)
        self.current = current
        self.temporal = nn.Sequential(
            nn.Conv1d(FRAME_SIZE, 24, 3), nn.Tanh(),
            nn.Conv1d(24, 24, 2), nn.Tanh(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(96, 48), nn.Tanh())

    def forward(self, observations):
        window = observations[:, self.current:].reshape(len(observations), -1, FRAME_SIZE)
        features = self.temporal(window.transpose(1, 2))
        return cat([observations[:, :self.current], features], dim=1)
