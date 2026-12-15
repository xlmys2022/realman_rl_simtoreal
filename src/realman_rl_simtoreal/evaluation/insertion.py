"""独立复位，确定性执行。指标来自每个物理步，评估不更新网络或归一化参数。"""
from collections import Counter
from dataclasses import asdict
import numpy as np

from ..tasks.insertion.env import InsertionEnv
from ..rl.common.inference import action_mean_jacobian
from ..rl.common.artifacts import cartesian_model_hashes, optimizer_steps
from ..tasks.insertion.geometry import physical_status, slot
from ..tasks.insertion.policy_io import FRAME_SIZE


def actual_gap(env):
    """仅用于离线评估和画面标注，控制器不依赖这一路读数。"""
    data = env.robot.data
    return slot(data.xpos[env.side_ids], data.xmat[env.side_ids].reshape(2, 3, 3))[2]


def history_sensitivity(model, observation, history_steps):
    """仅离线检查策略均值对既往交互的局部导数。排除窗口末尾的当前帧。"""
    jac = action_mean_jacobian(model, observation)
    past = jac[:, -history_steps*FRAME_SIZE:].reshape(len(jac), history_steps, FRAME_SIZE)[:, :-1]
    return dict(wrench=float(np.linalg.norm(past[:, :, :6])),
                command=float(np.linalg.norm(past[:, :, 16:22])),
                motion=float(np.linalg.norm(past[:, :, 22:28])))


def rollout(env, model, seed, tick=None, *, trace=False):
    obs, initial = env.reset(seed=seed)
    r = env.robot
    start_gap = actual_gap(env)
    direction = env.history.guide.direction
    samples = []
    peak_observation = None
    peak_lateral = -1.
    initial_xy = env.estimate.initial[:, :2].tolist()
    minimum = np.inf
    peak_load = peak_speed = penetration = mimic = max_motion = 0.
    residuals = []
    contacts = hold = rejects = 0
    max_slip = 0.
    if tick:
        tick(env, None)
    while True:
        # 纯规控诊断仍经过完全相同的合成、限幅和预检。
        action = np.zeros(env.action_space.shape) if model is None else model.predict(obs, deterministic=True)[0]
        before = env.sensors
        if trace and model is not None and env.history.guide.push and abs(before.wrench[0]) > peak_lateral:
            peak_lateral = abs(before.wrench[0])
            peak_observation = (env.steps+1, obs.copy())
        obs, _, terminated, truncated, info = env.step(action)
        residual = env.correction
        residuals.append(residual)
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
        rejects += env.servo.last_checks['collision_rejections']
        relative = env.sensors.tool.T @ (r.data.qpos[12:15]-env.sensors.tcp)
        max_slip = max(max_slip, np.linalg.norm(relative-env._grasp))
        if trace:
            # 一行对应一个控制周期。先决策，后记录物理响应，真值只在此核验。
            g, s = env.history.guide, env.sensors
            samples.append(dict(step=env.steps, time_s=env.steps*env.config.control_period,
                                action=action.tolist(), guide_m_rad=before.base.tolist(),
                                correction_m_rad=residual.tolist(), accepted_m_rad=env.accepted.tolist(),
                                tcp_delta_m=(s.tcp-before.tcp).tolist(), tip_m=s.tip.tolist(),
                                wrench_n_nm=s.wrench.tolist(), tracking_m=(s.reference-s.tcp).tolist(),
                                ik_fraction=env.servo.last_fraction, push=bool(g.push), opened=bool(g.opened),
                                retract=bool(g.retract), direction=g.direction, reobserve=env.history.look,
                                confidence=env.estimate.confidence.tolist(), fresh=env.estimate.visible.tolist(),
                                vision_age_s=(r.data.time-env.estimate.last_seen).tolist(),
                                estimated_gap_mm=float(s.gap*1000), true_gap_mm=float(actual_gap(env)*1000),
                                depth_mm=float(depth*1000), margin_mm=float(margin.min()*1000),
                                contact=bool(r.pushed)))
        if tick:
            tick(env, dict(info, depth_m=float(depth), margin_m=float(margin.min()), pushed=r.pushed,
                           residual_mm=float(1000*np.linalg.norm(residual[:3])),
                           residual_deg=float(np.rad2deg(np.linalg.norm(residual[3:])))))
        if terminated or truncated:
            break
    grip = r.policy.grip(r.model, r.data)
    diagnostic = {}
    if peak_observation is not None:
        step, selected = peak_observation
        diagnostic['history_sensitivity'] = dict(
            step=step, abs_fx_n=float(peak_lateral),
            **history_sensitivity(model, selected, env.config.history_steps))
    success = bool(info['is_success'] and minimum >= 0 and hold >= env.hold_ticks and grip.min() > .1)
    reason = 'unstable_grip' if info['is_success'] and not success else info['termination_reason']
    return dict(seed=int(seed), level=env.level, initial_xy_yaw=env.initial.tolist(),
                initial_visual_xy_m=initial_xy, observation_mode=env.config.observation_mode,
                camera_frames=env.estimate.captures, reobserved=env.history.reobserved,
                approach_s=env.approach_steps*env.config.control_period,
                total_duration_s=(env.approach_steps+env.steps)*env.config.control_period,
                **({'trace': samples} if trace else {}), **diagnostic,
                gap_mm=float(start_gap*1000), final_gap_mm=float(actual_gap(env)*1000),
                measured_gap_mm=float(initial['gap']*1000), measured_final_gap_mm=float(env.sensors.gap*1000),
                difficulty=env.difficulty, conditions=asdict(env.conditions) if env.conditions else None,
                first_direction=direction, retried=bool(env.history.guide.retry),
                collision_rejections=rejects, max_slip_mm=float(1000*max_slip),
                success=success, reason=reason, duration_s=env.steps*env.config.control_period,
                depth_mm=float(depth*1000), hold_s=hold*r.dt, margin_mm=float(minimum*1000),
                max_side_motion_mm=float(max_motion*1000), contact_steps=contacts,
                peak_filtered_load_n=peak_load, final_grip_n=grip.tolist(),
                peak_penetration_mm=float(penetration*1000), peak_jaw_speed=float(peak_speed),
                peak_mimic_rad=float(mimic),
                residual_mean_mm=float(1000*np.linalg.norm(np.array(residuals)[:, :3], axis=1).mean()),
                residual_mean_deg=float(np.rad2deg(np.linalg.norm(np.array(residuals)[:, 3:], axis=1).mean())))


def evaluate_batch(model, config, level, seeds, *, trace=False):
    def signature():
        if model is None:
            return None
        return (cartesian_model_hashes(model), model.num_timesteps, model._n_updates, optimizer_steps(model))

    before = signature()
    env = InsertionEnv(level, cache=False, config=config)
    try:
        rows = [rollout(env, model, seed, trace=trace) for seed in seeds]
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
                   contact_successes=sum(r['success'] and r['contact_steps'] > 0 for r in rows),
                   retries=sum(r['retried'] for r in rows),
                   peak_filtered_load_n=max(r['peak_filtered_load_n'] for r in rows),
                   mean_residual_mm=float(np.mean([r['residual_mean_mm'] for r in rows])))
    if successes:
        for key in ('duration_s', 'depth_mm', 'max_side_motion_mm'):
            summary['success_mean_'+key] = float(np.mean([r[key] for r in successes]))
    return summary
