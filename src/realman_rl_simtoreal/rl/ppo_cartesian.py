"""笛卡尔 PPO 模型创建、回调、权重与 checkpoint 契约。"""
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from ..utils.artifacts import write_json as _write_json, append_json, archive_sources
from .common.artifacts import cartesian_model_hashes, cartesian_provenance, optimizer_steps
from .common.inference import load_cpu_ppo
from ..tasks.grasp.tabletop_cartesian import CartesianTabletopConfig as Config
from ..paths import PROJECT_ROOT as ROOT, ROBOT_MODEL, TABLETOP_CARTESIAN_SCENE as DEFAULT_SCENE
from ..tasks.grasp.tabletop_policy_io import ACTION_CONTRACT, OBSERVATION_FIELDS, action_contract, observation_fields
from ..tasks.grasp.tabletop_cartesian_reward import REWARD
from ..robot.observation_poses import startup_contract
from ..robot.gripper import CONTACT_MEASUREMENT
from ..tasks.grasp.tabletop_policy_io import vision_contract
from .cartesian_policy import CartesianPPOPolicy
from .cartesian_reach_policy import CartesianGoalFeatures, ReachGraspPPOPolicy
from .vision_policy import VisualCartesianGoalFeatures, VisualReachGraspPPOPolicy


def write_json(path,value):
    return _write_json(path,value,ensure_ascii=False,allow_nan=True)


def capture_sources(folder):
    """Archive this feature's sources and shared assets as training provenance."""
    files={ROOT/name for name in cartesian_provenance(ROOT, DEFAULT_SCENE)}
    files.update((ROOT/'assets').rglob('*'))
    files.update((ROOT/'configs').rglob('*.json'))
    files.update((ROOT/'experiments/realman/configs').glob('calibration.local.json'))
    files.update((ROOT/'experiments/realman/configs').glob('cube_hsv.json'))
    files.update((ROOT/'scripts').rglob('*.py'))
    files.update(ROOT/name for name in ('pyproject.toml','requirements.txt','requirements-rl.txt','requirements-vision.txt'))
    archive_sources(Path(folder)/'source_snapshot.zip',sorted(files),root=ROOT)


def make_model(vector, *, seed, learning_rate, n_steps, batch_size, std, adaptive,
               exploration_profile, structured, vision, goal_features):
    """按真值或 RGB-D 观测契约创建既有的 PPO 策略与探索配置。"""
    exploration=dict(adaptive_exploration=adaptive,
        exploration_profile='distance' if vision else exploration_profile,
        exploration_distance=.04,motion_std_floor=.03,jaw_std_floor=.2,jaw_exploration_distance=.01,
        cage_xy_scale=.004,cage_z_scale=.005,grasp_offset_z=.003,jaw_far_std_floor=.1,
        jaw_held_std_floor=.1,grip_force_scale=.1,lift_exploration_gain=2.)
    policy_kwargs=dict(log_std_init=float(np.log(std)),**exploration)
    if structured:policy_kwargs.update(features_extractor_class=VisualCartesianGoalFeatures if vision else CartesianGoalFeatures,
                                      features_extractor_kwargs=goal_features)
    else:policy_kwargs['net_arch']=dict(pi=[128,128],vf=[128,128])
    policy_class=VisualReachGraspPPOPolicy if vision else ReachGraspPPOPolicy if structured else CartesianPPOPolicy
    model=PPO(policy_class,vector,
              learning_rate=learning_rate,n_steps=n_steps,batch_size=batch_size,
              n_epochs=10,gamma=REWARD['gamma'],gae_lambda=.95,clip_range=.2,ent_coef=.001,vf_coef=.5,
              max_grad_norm=.5,target_kl=.04,policy_kwargs=policy_kwargs,
              seed=seed,device='cpu',verbose=0)
    return model, exploration


def save(model,folder,config,complete=True):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);model.save(folder/'model.zip')
    write_json(folder/'config.json',config)
    write_json(folder/'state.json',dict(timesteps=int(model.num_timesteps),optimizer_steps=optimizer_steps(model),
        parameter_hashes=cartesian_model_hashes(model),completed_update=bool(complete and model.num_timesteps>0)))


def load(path,*,allow_legacy_startup=False,allow_legacy_observation=False):
    """加载 CPU 笛卡尔 PPO 及保存的 JSON 配置。

    核对启动姿态、动作和真值或视觉观测契约。显式的 legacy 参数仅用于原有权重迁移路径。
    """
    path=Path(path);config=json.loads((path.parent/'config.json').read_text())
    legacy=config.get('schema',1)<2 or 'startup_contract' not in config
    if legacy:
        if not allow_legacy_startup:
            raise ValueError('Legacy near-object startup checkpoint: evaluate only a model trained from a fixed observation pose; '
                             'old weights may be supplied to --init-model for retraining')
        expected_action,expected_fields=ACTION_CONTRACT,OBSERVATION_FIELDS
    else:
        cfg=Config(**config['environment'])
        # 新机型的观察位关节角和动力学不同。旧权重只通过显式迁移入口加载。
        if config['startup_contract']!=startup_contract(cfg.observation_pose, cfg.scene_profile) and not allow_legacy_startup:
            raise ValueError(f'Checkpoint startup contract does not match {ROBOT_MODEL}. '
                             'Use a checkpoint validated on this scene or transfer weights with --init-model.')
        expected_action,expected_fields=action_contract(cfg),observation_fields(cfg)
    if config.get('action_contract')!=expected_action or config.get('observation_fields')!=[list(v) for v in expected_fields]:
        raise ValueError('Expected this project\'s Cartesian checkpoint; joint-space legacy models are incompatible')
    if config.get('contact_measurement')!=CONTACT_MEASUREMENT and not allow_legacy_observation:
        raise ValueError('Checkpoint uses the old contact-force observation; use its archived source for historical evaluation '
                         'or --init-model to retrain with inward grip forces')
    model=load_cpu_ppo(path)
    vision=not legacy and cfg.observation_source=='rgbd_hsv'
    if vision!=isinstance(model.policy,VisualReachGraspPPOPolicy):
        raise ValueError('Checkpoint policy and camera observation contract do not match; retrain an explicit transfer')
    if vision and config.get('vision_contract')!=vision_contract(cfg):
        if not (allow_legacy_observation and config.get('vision_contract',{}).get('name') in
                ('wrist_rgbd_hsv_cube_v1','wrist_rgbd_hsv_cube_v2','wrist_rgbd_hsv_cube_v3')):
            raise ValueError('Unsupported visual sensor contract; transfer old visual weights through --init-model')
    if (model.observation_space.shape!=(sum(n for _,n in expected_fields),)
            or model.action_space.shape!=(expected_action['shape'],)):raise ValueError('Invalid policy dimensions')
    return model,config


class Audit(BaseCallback):
    """记录每个笛卡尔 PPO 回合的执行摘要并检查采样和观测的有效性。"""
    def __init__(self,folder):super().__init__();self.folder=Path(folder);self.episodes=[]
    def _on_step(self):
        raw=np.asarray(self.locals['actions']);applied=np.asarray(self.locals['clipped_actions'])
        if raw.shape[-1]!=self.model.action_space.shape[0] or not np.isfinite(raw).all() or not np.array_equal(np.clip(raw,-1,1),applied):
            raise ValueError('Invalid PPO Cartesian actions')
        for info,done in zip(self.locals['infos'],self.locals['dones']):
            if not info['observation_valid']:raise ValueError('Invalid observation')
            if done:
                row=dict(step=int(self.model.num_timesteps),success=info['is_success'],reason=info['termination_reason'],
                         detail=info['detail'],length=info['episode']['l'],return_=info['episode']['r'],
                         clearance_m=info['clearance_m'],max_hold_seconds=info['max_hold_seconds'],
                         max_clearance_m=info['max_clearance_m'],max_bilateral_force_n=info['max_bilateral_force_n'],
                         min_tcp_object_distance_m=info['min_tcp_object_distance_m'])
                self.episodes.append(row)
                append_json(self.folder/'episodes.jsonl',row,allow_nan=True)
        return True
