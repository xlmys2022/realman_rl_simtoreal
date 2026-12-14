"""用同一个 PPO 和优化器逐级扩大物块的位姿扰动。"""
from collections import Counter
from dataclasses import asdict
from time import perf_counter
import torch
from stable_baselines3.common.callbacks import BaseCallback

from ...tasks.insertion.env import InsertionEnv
from ...common.paths import INSERTION_SCENE
from ...rl.common.artifacts import cartesian_provenance
from ...rl.common.env_factory import grasp_training_vector
from ...rl.algorithms.ppo_grasp import save
from ...rl.algorithms.ppo_insertion import contract, make_model
from ...tasks.insertion.config import InsertionConfig
from ...tasks.insertion.geometry import LEVELS
from ...common.artifacts import append_json, empty_directory, dependency_versions, write_json


class Curriculum(BaseCallback):
    def __init__(self, folder, config):
        super().__init__()
        self.folder = folder
        self.config = config
        self.level = 1
        self.outcomes = Counter()
        self.total = Counter()
        self.start = perf_counter()

    def _on_step(self):
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            if done:
                self.outcomes[info['termination_reason']] += 1
                if info['level'] == self.level:
                    self.total[info['termination_reason']] += 1
        return True

    def _on_rollout_start(self):
        # SB3 的 rollout_end 在优化前触发，故在下一批采样开始前保存已完成更新的模型。
        if not self.num_timesteps:
            return
        self.record()
        if self.num_timesteps % self.config['checkpoint_interval'] == 0:
            save(self.model, self.folder/'checkpoints'/f'step_{self.num_timesteps:08d}', self.config)
        if self.level < len(LEVELS)-1 and self.total.total() >= 28:
            if self.total['success'] / self.total.total() >= .8:
                self.level += 1
                self.training_env.env_method('set_level', self.level)
                self.total.clear()
            elif self.total.total() >= 80:
                self.total.clear()

    def record(self):
        stats = dict(steps=self.num_timesteps, level=self.level, outcomes=dict(self.outcomes),
                     elapsed=round(perf_counter()-self.start, 2),
                     std=float(self.model.policy.log_std.detach().exp().mean()),
                     kl=float(self.logger.name_to_value.get('train/approx_kl', 0.)))
        append_json(self.folder/'progress.jsonl', stats)
        print(stats, flush=True)
        self.outcomes.clear()


def train(args):
    torch.set_num_threads(1)
    folder = empty_directory(args.run_dir)
    vector = grasp_training_vector(lambda: InsertionEnv(cache=True), args.n_envs, args.seed)
    try:
        model = make_model(vector, args.seed, args.n_steps, args.batch_size)
        config = dict(contract=contract(), seed=args.seed, n_envs=args.n_envs, steps=args.n_steps,
                      batch_size=args.batch_size, timesteps=args.timesteps,
                      checkpoint_interval=args.n_envs*args.n_steps*4, levels=LEVELS,
                      environment=asdict(InsertionConfig()),
                      versions=dependency_versions(['torch', 'mujoco', 'numpy', 'stable-baselines3']))
        write_json(folder/'sources.json', cartesian_provenance(scene=INSERTION_SCENE))
        callback = Curriculum(folder, config)
        model.learn(total_timesteps=args.timesteps, callback=callback)
        callback.record()
        save(model, folder/'final', config)
    finally:
        vector.close()
