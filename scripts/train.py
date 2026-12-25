"""三个任务的 PPO 训练。终端与 CSV 每次更新只输出一行。"""

import argparse
import csv
import json
from collections import deque
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecCheckNan

from realman_rl_simtoreal import DEFAULT_CALIBRATION, MODELS, ROOT, TABLETOP_SCENE, file_sha256, settings
from realman_rl_simtoreal.control import CONTACT_MEASUREMENT, startup_contract
from realman_rl_simtoreal.insertion import InsertionConfig, contract
from realman_rl_simtoreal.lift import REWARD, VISION_OBSERVATION_FIELDS
from realman_rl_simtoreal.policy import (
    VisualReachGraspPPOPolicy,
    insertion_kwargs,
    lift_kwargs,
    load_model,
    make_env,
    optimizer_steps,
)

METRICS = {'reach': 'goals_completed', 'lift': 'clearance_m', 'insertion': 'depth_mm'}


def save(folder, model, config):
    folder.mkdir(exist_ok=False)
    path = folder / 'model.zip'
    model.save(path)
    state = dict(
        completed_update=True,
        timesteps=model.num_timesteps,
        optimizer_steps=optimizer_steps(model),
        sha256=file_sha256(path),
    )
    config_path = folder / 'config.json'
    config_path.write_text(json.dumps(config, indent=2, allow_nan=False) + '\n')
    state['config_sha256'] = file_sha256(config_path)
    (folder / 'state.json').write_text(json.dumps(state, indent=2) + '\n')


class Progress(BaseCallback):
    def __init__(self, folder, config, stream, interval):
        super().__init__()
        self.folder, self.config, self.stream = folder, config, stream
        self.interval = interval
        self.recent = deque(maxlen=100)
        self.metric = METRICS[config['task']]
        self.writer = csv.writer(stream)
        self.writer.writerow(
            ['steps', 'episodes_100', 'success_rate', 'mean_return', self.metric, 'level', 'seconds']
        )
        self.start = monotonic()
        self.limit = config['environment'].get('uncertainty')
        self.level = self.limit if config.get('parent') else min(1, self.limit or 0)
        self.results = []

    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                success = info['is_success']
                self.recent.append((success, info['episode']['r'], info[self.metric]))
                if self.limit is not None and info['difficulty'] == self.level:
                    self.results.append(success)
        return True

    def report(self):
        means = [round(x, 5) for x in np.mean(self.recent, axis=0)] if self.recent else [''] * 3
        elapsed = round(monotonic() - self.start, 1)
        level = self.level if self.limit is not None else ''
        self.writer.writerow([self.num_timesteps, len(self.recent), *means, level, elapsed])
        self.stream.flush()
        success, ret, value = means
        details = f'成功率 {success:.1%} 平均回报 {ret:.3f} {self.metric} {value}' if self.recent else '尚无完整回合'
        print(f'{self.num_timesteps} 步  {details}  {elapsed}s', flush=True)

    def _on_rollout_start(self):
        # rollout_end 时 SB3 尚未进行优化。在下一次采样前读取已更新的权重。
        if not self.n_calls:
            return
        self.report()
        if self.interval and (self.n_calls // self.model.n_steps) % self.interval == 0:
            save(self.folder / f'step_{self.num_timesteps}', self.model, self.config)
        if self.limit is not None and self.level < self.limit and len(self.results) >= 28:
            if np.mean(self.results) >= 0.8:
                self.level += 1
                self.training_env.env_method('set_difficulty', self.level)
                self.results.clear()
            elif len(self.results) >= 80:
                self.results.clear()


def build_model(cfg, vector, parent):
    task, env = cfg['task'], cfg['environment']
    kwargs = cfg['ppo'].copy()
    kwargs['device'] = 'cpu'
    if parent:
        source, saved = load_model(parent, task)
        if saved['environment'] != env:
            raise ValueError('初始模型环境与当前设置不一致')
        cfg['parent'] = file_sha256(parent)
    if task == 'insertion':
        cfg['contract'] = contract(InsertionConfig(**env))
        if parent:
            if (source.n_envs, source.n_steps, source.batch_size) != (
                cfg['n_envs'],
                kwargs['n_steps'],
                kwargs['batch_size'],
            ):
                raise ValueError('Insertion 续训须保持并行数、采样步长和批量大小一致')
            source.set_env(vector)
            source.set_random_seed(cfg['seed'])
            return source
        kwargs['policy_kwargs'] = insertion_kwargs(env['history_steps'], 0.105)
        return PPO('MlpPolicy', vector, seed=cfg['seed'], **kwargs)

    if task == 'reach':
        model = PPO('MultiInputPolicy', vector, seed=cfg['seed'], **kwargs)
        if parent:
            model.policy.load_state_dict(source.policy.state_dict())
        model.reach_observation_mode = 'goal_relative_v3'
        model.reach_reward_configuration = dict(
            mode='reach_progress_v1', parameters=env['reward_progress_parameters']
        )
        return model

    cfg.update(
        startup_contract=startup_contract(),
        scene_sha256=file_sha256(TABLETOP_SCENE),
        vision_contract=dict(calibration_sha256=file_sha256(DEFAULT_CALIBRATION)),
        observation_fields=VISION_OBSERVATION_FIELDS,
        contact_measurement=CONTACT_MEASUREMENT,
        scripted_task_actions=False,
        reward=REWARD,
        cartesian_goal_features=cfg.pop('features'),
    )
    if not parent:
        source, saved = load_model(MODELS / 'reach/model.zip', 'reach')
    model = PPO(
        VisualReachGraspPPOPolicy,
        vector,
        seed=cfg['seed'],
        **kwargs,
        policy_kwargs=lift_kwargs(cfg['cartesian_goal_features'], cfg['std']),
    )
    with torch.no_grad():
        if parent:
            model.policy.load_state_dict(source.policy.state_dict())
        else:
            # 保留 Reach 臂分支迁移时的动作单位换算，夹爪增量从零开始。
            gain = 0.25 * saved['environment']['action_scale'] / (env['action_scale'] * env['cartesian_smoothing'])
            branches = model.policy.mlp_extractor.policy_net
            for i in (0, 2):
                branches['arm'][i].load_state_dict(source.policy.mlp_extractor.policy_net[i].state_dict())
            head = branches['arm'][-1]
            head.weight.copy_(source.policy.action_net.weight * gain)
            head.bias.copy_(source.policy.action_net.bias * gain)
            branches['jaw'][-1].weight.zero_()
            branches['jaw'][-1].bias.zero_()
        model.policy.log_std[-1] = np.log(cfg['jaw_std'])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=list(METRICS))
    parser.add_argument('--init-model', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--checkpoint-every', type=int, default=0, help='每 N 次完整更新保存一次，默认只保存最终模型')
    for key in ('steps', 'n-envs', 'n-steps', 'batch-size', 'seed'):
        parser.add_argument('--' + key, type=int)
    args = parser.parse_args()
    cfg = settings(args.task)
    cfg['task'] = args.task
    for key in ('steps', 'n_envs', 'n_steps', 'batch_size', 'seed'):
        value = getattr(args, key)
        if value is not None:
            (cfg['ppo'] if key in cfg['ppo'] else cfg)[key] = value
    n = cfg['n_envs']
    rollout = n * cfg['ppo']['n_steps']
    if (
        min(n, cfg['steps'], cfg['ppo']['n_steps']) < 1
        or not 1 < cfg['ppo']['batch_size'] <= rollout
        or cfg['seed'] < 0
        or args.checkpoint_every < 0
    ):
        parser.error('检查步数、种子和并行数，批量大小应为 2 至 n_envs × n_steps')
    folder = args.run_dir or ROOT / 'outputs' / datetime.now().strftime(args.task + '_%Y%m%d_%H%M%S')
    if folder.exists() and any(folder.iterdir()):
        parser.error('输出目录须为空')
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)

    def factory():
        env = make_env(args.task, cfg['environment'], training=True)
        if args.task == 'insertion' and not args.init_model:
            env.set_difficulty(min(1, cfg['environment']['uncertainty']))
        return env

    vector = make_vec_env(
        factory,
        n_envs=n,
        seed=cfg['seed'],
        vec_env_cls=SubprocVecEnv if n > 1 else None,
        vec_env_kwargs=dict(start_method='fork') if n > 1 else None,
    )
    try:
        model = build_model(cfg, VecCheckNan(vector, raise_exception=True), args.init_model)
        with (folder / 'train.csv').open('x', newline='') as stream:
            callback = Progress(folder, cfg, stream, args.checkpoint_every)
            model.learn(
                cfg['steps'], callback=callback, reset_num_timesteps=model.num_timesteps == 0, log_interval=None
            )
            callback.report()
        save(folder / 'final', model, cfg)
        print(folder / 'final/model.zip')
    finally:
        vector.close()


if __name__ == '__main__':
    main()
