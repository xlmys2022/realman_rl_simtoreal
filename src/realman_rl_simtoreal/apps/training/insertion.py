"""用同一个 PPO 和优化器逐级增加几何或接触不确定性。"""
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
from ...rl.algorithms.ppo_insertion import contract, load, make_model
from ...tasks.insertion.config import InsertionConfig
from ...tasks.insertion.geometry import LEVELS
from ...common.artifacts import append_json, empty_directory, dependency_versions, file_sha256, write_json


class Curriculum(BaseCallback):
    def __init__(self, folder, config):
        super().__init__()
        self.folder = folder
        self.config = config
        target = config['environment']['uncertainty']
        self.contact = target is not None
        self.limit = target if self.contact else len(LEVELS)-1
        self.level = self.limit if config.get('parent') else min(1, self.limit)
        self.outcomes = Counter()
        self.total = Counter()
        self.start = perf_counter()

    def _on_step(self):
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            if done:
                self.outcomes[info['termination_reason']] += 1
                if info.get('difficulty', info['level']) == self.level:
                    self.total[info['termination_reason']] += 1
        return True

    def _on_rollout_start(self):
        # SB3 的 rollout_end 在优化前触发，故在下一批采样开始前保存已完成更新的模型。
        if not self.n_calls:
            return
        self.record()
        if self.num_timesteps % self.config['checkpoint_interval'] == 0:
            save(self.model, self.folder/'checkpoints'/f'step_{self.num_timesteps:08d}', self.config)
        if self.level < self.limit and self.total.total() >= 28:
            if self.total['success'] / self.total.total() >= .8:
                self.level += 1
                self.training_env.env_method('set_difficulty' if self.contact else 'set_level', self.level)
                self.total.clear()
            elif self.total.total() >= 80:
                self.total.clear()

    def record(self):
        stats = dict(steps=self.num_timesteps, level=self.level, outcomes=dict(self.outcomes),
                     elapsed=round(perf_counter()-self.start, 2),
                     std=float(self.model.policy.log_std.detach().exp().mean()),
                     kl=float(self.logger.name_to_value.get('train/approx_kl', 0.)))
        if self.contact:
            stats.update(level=5, difficulty=self.level)
        append_json(self.folder/'progress.jsonl', stats)
        print(stats, flush=True)
        self.outcomes.clear()


def train(args):
    torch.set_num_threads(1)
    settings = InsertionConfig(uncertainty=args.uncertainty, observation_mode=args.observation_mode,
                               history_steps=args.history_steps)
    parent = None
    if args.init_model:
        model, saved = load(args.init_model)
        if (saved['contract'] != contract(settings) or model.n_envs != args.n_envs
                or model.n_steps != args.n_steps or model.batch_size != args.batch_size):
            raise ValueError('Initial policy contract, vector size or PPO batch settings differ')
        parent = dict(sha256=file_sha256(args.init_model), timesteps=model.num_timesteps)
    folder = empty_directory(args.run_dir)

    def make_env():
        if args.uncertainty is None:
            return InsertionEnv(level=len(LEVELS)-1 if parent else 1, cache=True, config=settings)
        env = InsertionEnv(level=5, config=settings, focus_contact=True)
        if not parent:
            env.set_difficulty(min(1, args.uncertainty))
        return env

    vector = grasp_training_vector(make_env, args.n_envs, args.seed)
    try:
        # 分区摩擦下随机抖动容易打断窄缝接触，降低初始探索方差，不限制残差满幅。
        exploration = .11 if args.uncertainty is None else .105
        if parent:
            model.set_env(vector)
            model.set_random_seed(args.seed)
            exploration = float(model.policy.log_std.detach().exp().mean())
        else:
            model = make_model(vector, args.seed, args.n_steps, args.batch_size, exploration=exploration,
                               history_steps=settings.history_steps)
        config = dict(contract=contract(settings), seed=args.seed, n_envs=args.n_envs, steps=args.n_steps,
                      parent=parent, batch_size=args.batch_size, timesteps=args.timesteps, exploration=exploration,
                      checkpoint_interval=args.n_envs*args.n_steps*4, levels=LEVELS,
                      environment=asdict(settings), focus_contact=args.uncertainty is not None,
                      versions=dependency_versions(['torch', 'mujoco', 'numpy', 'stable-baselines3', 'opencv-python-headless']))
        write_json(folder/'sources.json', cartesian_provenance(scene=INSERTION_SCENE))
        callback = Curriculum(folder, config)
        model.learn(total_timesteps=args.timesteps, callback=callback, reset_num_timesteps=not parent)
        callback.record()
        save(model, folder/'final', config)
    finally:
        vector.close()
