"""纯 PPO 抓取回合的执行交接。设备层负责验收后的同步传输和止停。"""

import numpy as np

from ..hardware.safety import MotionLimits, MotionSafetyError
from ..tasks.grasp.tabletop_policy_io import VisualPolicyProprioception


def execute_ppo_grasp(policy, transport, limits, confirm):
    """执行人工批准的一次有界回合。

    transport 的 check_ready 返回已经核验的设备快照。capture_confirmed_start
    核对确认期间状态并采集新鲜起始帧、米制本体量和腕姿。advance_policy_cycle
    对单个 PPO 请求做关节、碰撞、回执与时序保护，返回下一周期的真实本体量。
    stop_and_hold 停止新的运动请求并维持经核对的持物状态。实际传输须先完成现场验收。
    """
    if not isinstance(limits, MotionLimits):
        raise MotionSafetyError('PPO 抓取需要现场运动限值')
    if not callable(confirm):
        raise MotionSafetyError('PPO 抓取需要人工确认')
    if not np.allclose(limits.T_flange_tcp, policy.calibration.T_flange_tcp, atol=1e-6, rtol=0):
        raise MotionSafetyError('现场 TCP 与策略保存的标定不一致')
    policy.reset()
    snapshot = transport.check_ready(limits)
    details = dict(snapshot, checkpoint_sha256=policy.checkpoint_sha256,
                   control_period_s=policy.config.control_period, max_policy_steps=policy.config.max_steps,
                   max_policy_duration_s=policy.config.control_period*policy.config.max_steps,
                   workspace_min_m=list(limits.workspace_min_m), workspace_max_m=list(limits.workspace_max_m),
                   max_tcp_speed_m_s=limits.max_linear_speed_m_s)
    if confirm('ppo_grasp', details) is not True:
        raise MotionSafetyError('PPO 抓取回合未获人工确认')
    frame, sample, rotation = transport.capture_confirmed_start(snapshot)
    attempted = False
    try:
        _guard_sample(sample, limits)
        decision = policy.start(frame, sample, tcp_rotation_base=rotation)
        while decision['status'] == 'policy_request':
            limits.require_segment(sample.tcp_reference_base_m, decision['sim_envelope_ik_candidate_base_m'])
            # 下发异常也可能已经运动。进入该调用前就记录需要止停。
            attempted = True
            sample = transport.advance_policy_cycle(
                cycle=decision['cycle'], scheduled_s=decision['scheduled_s'],
                normalized_action=decision['action'],
                tcp_candidate_base_m=decision['sim_envelope_ik_candidate_base_m'],
                jaw_target_m=decision['jaw_target_m'])
            _guard_sample(sample, limits)
            decision = policy.step(sample)
    except BaseException as exc:
        if attempted:
            try:
                transport.stop_and_hold('ppo_fault')
            except Exception as stop_error:
                exc.add_note(f'PPO 故障止停未确认 · {stop_error}')
        raise
    if attempted:
        transport.stop_and_hold(decision['status'])
    # 本体估计仅结束策略回合，实物成功由独立验收记录。
    return {**decision, 'motion_sent': attempted}


def _guard_sample(sample, limits):
    if not isinstance(sample, VisualPolicyProprioception):
        raise MotionSafetyError('PPO 执行需要实测本体状态')
    limits.require_in_workspace(sample.tcp_base_m, '实测 TCP')
    if np.linalg.norm(sample.tcp_velocity_base_m_s) > limits.max_linear_speed_m_s:
        raise MotionSafetyError('实测 TCP 线速度超出现场限值')
