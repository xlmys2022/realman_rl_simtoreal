"""插入策略使用标准 SB3 MLP，检查点沿用项目内的三文件格式。"""
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

from ...common.paths import INSERTION_SCENE
from ...tasks.insertion.policy_io import FIELDS, SCALE
from ...common.artifacts import file_sha256
from ..common.artifacts import cartesian_model_hashes, optimizer_steps
from ..common.inference import load_cpu_ppo


def contract():
    return dict(task='insertion_v1', fields=[list(f) for f in FIELDS], scale=SCALE.tolist(),
                scene=file_sha256(INSERTION_SCENE))


def make_model(vector, seed, steps, batch_size):
    # 初始均值接近零，让基础控制器在训练初期即可提供完整的成功轨迹。
    return PPO('MlpPolicy', vector, device='cpu', seed=seed, learning_rate=.0001,
               n_steps=steps, batch_size=batch_size, n_epochs=6, target_kl=.018,
               gamma=.99, gae_lambda=.95, clip_range=.2,
               policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[128, 128]),
                                  log_std_init=float(np.log(.11))))


def load(path):
    path = Path(path)
    config = json.loads((path.parent/'config.json').read_text())
    state = json.loads((path.parent/'state.json').read_text())
    if config['contract'] != contract():
        raise ValueError('Insertion scene or policy contract changed')
    model = load_cpu_ppo(path)
    if (model.num_timesteps != state['timesteps'] or not state['completed_update']
            or cartesian_model_hashes(model) != state['parameter_hashes']
            or optimizer_steps(model) != state['optimizer_steps']):
        raise ValueError('Checkpoint state mismatch')
    return model, config
