"""用已验收的纯 PPO 检查点生成只读真机动作请求。"""

import json
from pathlib import Path

import numpy as np

from ..paths import PROJECT_ROOT
from ..simulation.motion.cartesian_request import project_tcp_reference
from ..simulation.runtime.observation_presets import REALMAN_TRANSFER_PROFILE, observation_preset
from ..tasks.grasp.tabletop_cartesian import CartesianTabletopConfig
from ..tasks.grasp.tabletop_policy_io import VisualPolicyProprioception
from ..utils.artifacts import file_sha256
from .calibration import DEFAULT_CALIBRATION, load_calibration
from .policy_io import RealVisualPolicyIO


DEFAULT_PPO_CHECKPOINT = (
    PROJECT_ROOT / 'outputs/grasp/ppo/tabletop_cartesian/realman_transfer'
    / 'pure_transfer_seed19609_initial_rgbd_contact/checkpoints/step_00008192/model.zip'
)


class RealPPOShadow:
    """用同源编解码跑一个回合。参考和 IK 反馈由调用端实际提供。"""

    def __init__(self, checkpoint, *, cycle_tolerance_s, max_skipped_cycles=0, control_period_s=None):
        from ..rl.ppo_cartesian import hashes, load
        from ..rl.vision_policy import VisualReachGraspNetworks, VisualReachGraspPPOPolicy

        self.checkpoint = Path(checkpoint).resolve()
        self.model, saved = load(self.checkpoint)
        self.config = CartesianTabletopConfig(**saved['environment'])
        if (self.config.scene_profile != REALMAN_TRANSFER_PROFILE or not self.config.vision_initial_only
                or self.config.jaw_control != 'delta' or self.config.uses_orientation_actions
                or self.model.observation_space.shape != (29,) or self.model.action_space.shape != (4,)
                or type(self.model.policy) is not VisualReachGraspPPOPolicy
                or type(self.model.policy.mlp_extractor) is not VisualReachGraspNetworks
                or saved.get('scripted_task_actions') is not False):
            raise ValueError('真机影子运行需要单帧 realman_transfer 纯 PPO 检查点')
        state = json.loads(self.checkpoint.with_name('state.json').read_text(encoding='utf-8'))
        if (state.get('completed_update') is not True or state.get('timesteps') != self.model.num_timesteps
                or state.get('parameter_hashes') != hashes(self.model)):
            raise ValueError('检查点参数与训练状态记录不一致')
        period = self.config.control_period if control_period_s is None else control_period_s
        if not self.config.control_period <= period <= self.config.vision_timeout:
            raise ValueError('真机控制周期须在训练周期与本体有效期之间')
        if not 0 <= cycle_tolerance_s < period / 2:
            raise ValueError('采样抖动限值必须小于半个策略周期')
        if max_skipped_cycles is None:
            slots = int((self.config.vision_timeout - 2 * cycle_tolerance_s) / period)
            max_skipped_cycles = min(2, max(0, slots - 1))
        if (type(max_skipped_cycles) is not int or max_skipped_cycles < 0
                or (max_skipped_cycles + 1) * period + 2 * cycle_tolerance_s > self.config.vision_timeout):
            raise ValueError('允许跳过的反馈周期超出初始视觉估计的有效时间')
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        self.calibration = load_calibration(self.config.hand_eye_file or DEFAULT_CALIBRATION)
        self.control_period_s = period
        self.cycle_tolerance_s = cycle_tolerance_s
        self.max_skipped_cycles = max_skipped_cycles
        from ..simulation.runtime.tabletop import TabletopRuntime

        scene = TabletopRuntime(self.config)
        base = scene.model.body('base_link')
        if base.parentid != 0 or not np.allclose(base.quat, [1., 0., 0., 0.], atol=1e-12):
            raise ValueError('该场景需要显式的世界系到控制器 Base 变换')
        start = observation_preset(self.config.observation_pose, self.config.scene_profile)
        self.start_tcp_base_m = np.asarray(start.tcp_m) - scene.base_position
        self.start_rotation_base = np.asarray(start.tool_rotation)
        self._workspace_low_m = np.asarray(self.config.workspace_low) - scene.base_position
        self._workspace_high_m = np.asarray(self.config.workspace_high) - scene.base_position
        self.interface = RealVisualPolicyIO(self.config)
        self.reset()

    def reset(self):
        self.interface.reset()
        self._epoch_s = None
        self._last_timestamp_s = None
        self._cycle = 0
        self._ended = False
        self._has_start_frame = False
        self._start_confirmed_by_sample = False
        self._start_position = self.start_tcp_base_m

    def prepare_start_frame(self, frame, *, reuse_detection=False):
        """在取首条实时本体样本前锁存已配对的检测，避免占用第一个控制周期。"""
        if self._epoch_s is not None or self._ended or self._has_start_frame:
            raise ValueError('开始新回合前需重置策略')
        if self.interface.ingest_frame(frame, reuse_detection=reuse_detection) is None:
            self._ended = True
            raise ValueError('首帧未检测到有效方块')
        self._has_start_frame = True

    def start(self, frame, sample, *, tcp_rotation_base, pregrasp_tcp_base_m=None):
        """用一个已配对的静止帧开启回合，返回第一条请求。"""
        if self._epoch_s is not None or self._ended:
            raise ValueError('开始新回合前需重置影子运行')
        rotation = np.asarray(tcp_rotation_base, dtype=float)
        if rotation.shape != (3, 3) or not np.allclose(rotation, self.start_rotation_base, atol=.005, rtol=0):
            self._ended = True
            raise ValueError('起始腕姿与训练观察位不一致')
        if frame is not None:
            self.prepare_start_frame(frame)
        if not self._has_start_frame:
            self._ended = True
            raise ValueError('第一步需要配对的 RGB-D 帧')
        if pregrasp_tcp_base_m is not None:
            pregrasp = np.asarray(pregrasp_tcp_base_m, dtype=float)
            if pregrasp.shape != (3,) or not np.isfinite(pregrasp).all():
                raise ValueError('抬升策略需要有效的预夹取 TCP')
            self._start_position = pregrasp
        self._start_confirmed_by_sample = True
        return self.step(sample)

    def step(self, sample):
        """按固定时钟消费实测样本。真机可显式允许有限的缺测周期。"""
        from ..rl.ppo_cartesian import deterministic_action
        if self._ended:
            raise ValueError('影子回合已结束，重新定位后再运行')
        try:
            if not isinstance(sample, VisualPolicyProprioception):
                raise ValueError('影子运行需要同一 Base 下的实测 SI 样本和控制器参考')
            stamp = sample.timestamp_s
            if self._epoch_s is None:
                if not self._start_confirmed_by_sample:
                    raise ValueError('第一步需要配对的 RGB-D 与本体样本')
                if np.linalg.norm(sample.tcp_base_m - self._start_position) > .001:
                    pose = '训练观察位' if self._start_position is self.start_tcp_base_m else '预夹取交接位'
                    raise ValueError(f'首条 TCP 与{pose}相差超过 1 mm')
                if not np.isclose(sample.jaw_reference_m, self.config.initial_width, atol=1e-6, rtol=0):
                    raise ValueError('首条夹爪逻辑参考必须与检查点初始开口一致')
                self._epoch_s = stamp
            period = self.control_period_s
            cycle = round((stamp - self._epoch_s) / period)
            target_s = self._epoch_s + cycle * period
            elapsed = None if self._last_timestamp_s is None else stamp - self._last_timestamp_s
            if (not 0 <= cycle - self._cycle <= self.max_skipped_cycles
                    or (elapsed is not None and elapsed <= 0.)
                    or abs(stamp - target_s) > self.cycle_tolerance_s + 1e-9):
                raise ValueError('本体样本偏离策略固定时钟，重新定位后再运行')
            observer = self.interface.observer
            if cycle > self._cycle:
                if elapsed is None or elapsed > self.config.vision_timeout:
                    raise ValueError('本体样本间隔超出初始估计有效时间')
                # 缺测期间的持续夹持无法核验，从恢复后的新测量重新累计。
                observer.hold_s = 0.
                observer.last_timestamp_s = stamp
            observation = self.interface.observation(sample)
            self._last_timestamp_s = stamp
            result = dict(cycle=cycle, timestamp_s=stamp, scheduled_s=target_s,
                          timing_error_s=stamp-target_s, actual_step_dt_s=elapsed,
                          estimate_hold_s=observer.hold_s, physical_success=None,
                          estimate_base_m=observer.visual_state['position_m'].tolist(),
                          policy_observation=observation.tolist(), motion_sent=False)
            if observer.hold_s + 1e-9 >= self.config.hold_seconds + self.config.vision_hold_margin:
                self._ended = True
                return dict(result, status='hold_estimated_requires_independent_confirmation')
            if cycle >= self.config.max_steps:
                self._ended = True
                return dict(result, status='time_limit')
            raw = deterministic_action(self.model, observation)
            if not np.isfinite(raw).all():
                raise ValueError('PPO 动作包含非有限值')
            action = np.clip(raw, -1., 1.).astype(np.float32)
            request = self.interface.decode_action(action, sample.jaw_reference_m)
            # 这与仿真使用相同的平滑、滞后与工作空间数学。结果仍在 IK 和现场限界之前。
            _, candidate, limited = project_tcp_reference(
                sample.tcp_reference_base_m, sample.tcp_base_m, request.tcp_delta_m,
                smoothing=self.config.cartesian_smoothing, max_lag_m=self.config.max_reference_lag,
                workspace_low_m=self._workspace_low_m, workspace_high_m=self._workspace_high_m)
            self._cycle = cycle + 1
            return dict(result, status='policy_request', raw_action=raw.tolist(), action=action.tolist(),
                        tcp_delta_base_m=request.tcp_delta_m.tolist(), jaw_target_m=request.jaw_width_m,
                        sim_envelope_ik_candidate_base_m=candidate.tolist(), sim_workspace_limited=limited)
        except (ValueError, RuntimeError):
            self._ended = True
            raise
