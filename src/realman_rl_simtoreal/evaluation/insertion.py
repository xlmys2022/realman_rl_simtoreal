"""独立复位，确定性执行。指标来自每个物理步，评估不更新网络或归一化参数。"""
from collections import Counter
import numpy as np

from ..envs.insertion.insertion_env import InsertionEnv
from ..rl.common.artifacts import cartesian_model_hashes, optimizer_steps
from ..tasks.insertion.policy_io import decode
from ..tasks.insertion.geometry import physical_status


def rollout(env, model, seed, tick=None):
    obs, initial = env.reset(seed=seed)
    r = env.robot
    minimum = np.inf
    peak_load = peak_speed = penetration = mimic = max_motion = 0.
    residuals = []
    contacts = hold = 0
    if tick:
        tick(env, None)
    while True:
        action, _ = model.predict(obs, deterministic=True)
        residual = decode(action, env.sensors.tip[2])
        residuals.append(residual)
        obs, _, terminated, truncated, info = env.step(action)
        # 根据三刚体历史复核保持时长和全程边界，防止奖励或终止状态被当成几何成功。
        margin, valid, depth = physical_status(r.poses, r.velocities, r.gripped)
        bad = np.flatnonzero(~valid)
        hold = len(valid)-1-int(bad[-1]) if bad.size else hold+len(valid)
        minimum = min(minimum, margin.min())
        max_motion = max(max_motion, np.linalg.norm(
            r.poses[:, 1:, :2]-env.initial[:, :2], axis=-1).max())
        peak_load = max(peak_load, info['force_n'])
        peak_speed = max(peak_speed, r.peak_speed)
        penetration = max(penetration, r.penetration)
        mimic = max(mimic, r.mimic)
        contacts += int(r.pushed)
        if tick:
            tick(env, dict(info, residual_mm=float(1000*np.linalg.norm(residual[:3])),
                           residual_deg=float(np.rad2deg(np.linalg.norm(residual[3:])))))
        if terminated or truncated:
            break
    grip = r.policy.grip(r.model, r.data)
    success = bool(info['is_success'] and minimum >= 0 and hold >= env.hold_ticks and grip.min() > .1)
    reason = 'unstable_grip' if info['is_success'] and not success else info['termination_reason']
    return dict(seed=int(seed), level=env.level, initial_xy_yaw=env.initial.tolist(),
                gap_mm=float(initial['gap']*1000), final_gap_mm=float(env.sensors.gap*1000),
                success=success, reason=reason, duration_s=env.steps*env.config.control_period,
                depth_mm=float(depth*1000), hold_s=hold*r.dt, margin_mm=float(minimum*1000),
                max_side_motion_mm=float(max_motion*1000), contact_steps=contacts,
                peak_filtered_load_n=peak_load, final_grip_n=grip.tolist(),
                peak_penetration_mm=float(penetration*1000), peak_jaw_speed=float(peak_speed),
                peak_mimic_rad=float(mimic),
                residual_mean_mm=float(1000*np.linalg.norm(np.array(residuals)[:, :3], axis=1).mean()),
                residual_mean_deg=float(np.rad2deg(np.linalg.norm(np.array(residuals)[:, 3:], axis=1).mean())))


def evaluate_batch(model, config, level, seeds):
    def signature():
        return (cartesian_model_hashes(model), model.num_timesteps, model._n_updates, optimizer_steps(model))

    before = signature()
    env = InsertionEnv(level, cache=False, config=config)
    try:
        rows = [rollout(env, model, seed) for seed in seeds]
    finally:
        env.close()
    if before != signature():
        raise RuntimeError('Evaluation modified the policy')
    return rows


def summarize(rows):
    successes = [r for r in rows if r['success']]
    narrow = [r for r in rows if r['gap_mm'] < 20.]
    summary = dict(episodes=len(rows), successes=len(successes),
                   success_rate=len(successes)/len(rows), outcomes=dict(Counter(r['reason'] for r in rows)),
                   narrow_episodes=len(narrow), narrow_successes=sum(r['success'] for r in narrow),
                   contact_episodes=sum(r['contact_steps'] > 0 for r in rows),
                   peak_filtered_load_n=max(r['peak_filtered_load_n'] for r in rows),
                   mean_residual_mm=float(np.mean([r['residual_mean_mm'] for r in rows])))
    if successes:
        for key in ('duration_s', 'depth_mm', 'max_side_motion_mm'):
            summary['success_mean_'+key] = float(np.mean([r[key] for r in successes]))
    return summary
