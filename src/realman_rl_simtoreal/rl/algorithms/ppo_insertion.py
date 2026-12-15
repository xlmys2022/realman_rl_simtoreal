"""固定历史窗口的插入 PPO。模型和传感器、动作定义一起校验。"""
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

from ...common.paths import INSERTION_SCENE
from ...robot.perception.calibration import DEFAULT_CALIBRATION
from ...robot.perception.insertion import SIDE_HSV
from ...tasks.insertion.config import InsertionConfig, OBSERVATION_TCP
from ...tasks.insertion.policy_io import ACTIONS, ACTION_SCALE, FRAME_FIELDS, SCALE, fields
from ...common.artifacts import file_sha256
from ..common.artifacts import cartesian_model_hashes, optimizer_steps
from ..common.inference import load_cpu_ppo
from ..policies.insertion import ContactFeatures


def contract(config):
    return dict(task='insertion_v3', guide='contact_travel_v2', fields=[list(f) for f in fields(config.history_steps)],
                frame=[list(f) for f in FRAME_FIELDS], history_steps=config.history_steps,
                actions=list(ACTIONS), action_scale=ACTION_SCALE.tolist(), motion_scale=SCALE.tolist(),
                scene=file_sha256(INSERTION_SCENE), calibration=file_sha256(DEFAULT_CALIBRATION),
                support='uniform' if config.uncertainty is None else 'two_8mm_rails',
                observation_mode=config.observation_mode, control_period=config.control_period,
                observation_tcp=list(OBSERVATION_TCP), hsv=[[list(lo), list(hi)] for lo, hi in SIDE_HSV])


def make_model(vector, seed, steps, batch_size, *, history_steps, exploration=.11):
    return PPO('MlpPolicy', vector, device='cpu', seed=seed, learning_rate=.0002,
               n_steps=steps, batch_size=batch_size, n_epochs=6, target_kl=.018,
               gamma=.99, gae_lambda=.95, clip_range=.2,
               policy_kwargs=dict(features_extractor_class=ContactFeatures,
                                  features_extractor_kwargs=dict(history_steps=history_steps),
                                  net_arch=dict(pi=[64, 64], vf=[128, 128]),
                                  log_std_init=float(np.log(exploration))))


def load(path):
    path = Path(path)
    config = json.loads((path.parent/'config.json').read_text())
    state = json.loads((path.parent/'state.json').read_text())
    if config['contract'] != contract(InsertionConfig(**config['environment'])):
        raise ValueError('Insertion observation contract mismatch. Use a v3 checkpoint.')
    model = load_cpu_ppo(path)
    if (model.num_timesteps != state['timesteps'] or not state['completed_update']
            or cartesian_model_hashes(model) != state['parameter_hashes']
            or optimizer_steps(model) != state['optimizer_steps']):
        raise ValueError('Checkpoint state mismatch')
    return model, config
