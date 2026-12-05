"""将现有 Reach 与视觉 Lift 检查点接到真机的 Base 系与码制。"""

import json
from pathlib import Path

import mujoco
import numpy as np

from ..paths import DEFAULT_SCENE, OUTPUTS
from ..control.cartesian import limit_tcp_request, project_tcp_reference
from ..control.kinematics import Kinematics
from ..robot.observation_poses import REALMAN_TRANSFER_PROFILE, observation_preset
from ..tasks.grasp.tabletop_cartesian import CartesianTabletopConfig
from ..robot.realman_config import REALMAN_TABLETOP
from ..robot.state import CartesianFeedback
from ..utils.artifacts import file_sha256
from ..perception.calibration import DEFAULT_CALIBRATION, load_calibration
from ..perception.rgbd import RgbdFrame
from ..tasks.grasp.tabletop_policy_io import VisualPolicyObserver, decode_cartesian_action, make_visual_tracker


DEFAULT_PPO_CHECKPOINT = (
    OUTPUTS / 'grasp/ppo/tabletop_cartesian/realman_transfer'
    / 'pure_transfer_seed19609_initial_rgbd_contact/checkpoints/step_00008192/model.zip'
)

DEFAULT_REACH_CHECKPOINT = OUTPUTS / 'reach/ppo/random_start_multi_20cm_seed2027_continue/final/model.zip'


class RealPPOReach:
    """用现有 Reach 观测变换生成三轴请求，夹爪保持观察位开口。"""

    def __init__(self, checkpoint, observation_tcp_base_m, cartesian_config, *, monitor=None):
        from ..rl.ppo import load_ppo

        self.checkpoint = Path(checkpoint).resolve()
        self.model, self.transform, saved = load_ppo(self.checkpoint)
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        environment = saved['environment']
        self.max_steps = environment['max_episode_steps']
        self.action_scale = environment['action_scale']
        self.target_radius = environment['target_radius']
        if (self.transform.observation_mode not in ('goal_relative_v2', 'goal_relative_v3')
                or saved.get('pure_rl') is not True or self.model.action_space.shape != (3,)
                or not np.all(self.model.action_space.low == -1.)
                or not np.all(self.model.action_space.high == 1.)
                or environment['control_period'] != cartesian_config.control_period
                or not 0 < self.action_scale <= .01 or type(self.max_steps) is not int or self.max_steps < 1
                or not .001 < self.target_radius):
            raise ValueError('真机 Reach 需要已训练的宽范围三轴目标条件 PPO 检查点')
        state = json.loads(self.checkpoint.with_name('state.json').read_text(encoding='utf-8'))
        if state.get('completed_update_stage') is not True or state.get('actual_timesteps') != self.model.num_timesteps:
            raise ValueError('Reach 检查点须来自已完成的训练更新')
        self.config = cartesian_config
        self._monitor = monitor
        # 原环境和 RealMan Base 的 XYZ 同向。将固定观察位映射到 Reach 训练原点。
        home = Kinematics(mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE))).home_position
        self._observation_tcp = np.asarray(observation_tcp_base_m, dtype=float)
        self._source_offset = home - self._observation_tcp

    def check_target(self, target):
        distance = np.linalg.norm(target - self._observation_tcp)
        if not .002 < distance <= self.target_radius:
            raise ValueError('预夹取位须与默认观察位分离，且位于 Reach 检查点的目标半径内')

    def request(self, sample, target):
        """返回网络输出、训练 Box 裁剪和米制 TCP 候选，供伺服执行与日志复核。"""
        from ..rl.common.inference import deterministic_action

        actual, reference = sample.tcp_base_m, sample.tcp_reference_base_m
        observation = self.transform.encode(dict(observation=np.r_[target - reference, reference - actual],
                                                 achieved_goal=actual + self._source_offset,
                                                 desired_goal=target + self._source_offset))
        # 沿用 SB3 ActorCriticPolicy 的 predict 语义，一次前向同时取得原值与裁剪值。
        self.model.policy.set_training_mode(False)
        if self._monitor is None:
            raw = deterministic_action(self.model, observation)
        else:
            raw = self._monitor.measure('inference', deterministic_action, self.model, observation)
        space = self.model.action_space
        action = self.model.policy.unscale_action(raw) if self.model.policy.squash_output else np.clip(raw, space.low, space.high)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError('PPO Reach 动作须为有限的三轴增量')
        c = self.config
        delta = limit_tcp_request(action * self.action_scale, speed_limit_m_s=c.tcp_request_speed_limit_m_s,
                                  control_period_s=c.control_period)
        # Reach 的下界是现场计算的预夹取高度，Z 不进入夹持阶段的空间。
        _, candidate, limited = project_tcp_reference(reference, actual, delta, smoothing=c.cartesian_smoothing,
                                                      max_lag_m=c.max_reference_lag,
                                                      workspace_low_m=(-np.inf, -np.inf, target[2]),
                                                      workspace_high_m=(np.inf, np.inf, np.inf))
        return dict(raw_action=raw.tolist() if np.isfinite(raw).all() else None, action=action.tolist(),
                    tcp_delta_base_m=delta.tolist(), tcp_candidate_base_m=candidate.tolist(),
                    jaw_target_m=c.initial_width, pregrasp_floor_limited=limited)


class RealVisualPolicyIO:
    """接收 Base/Grip_plus 配对的 RGB-D 与本体数据，用于离线或影子运行。

    RGB-D 可来自 RealCubeLocalizer 的对齐帧。TCP 参考、米制夹距及速度、IK 接受比例
    由调用端提供。当前原始开口反馈及单段直线 SDK 回执无法提供这些通道。
    """

    def __init__(self, config):
        if config.scene_profile != REALMAN_TRANSFER_PROFILE:
            raise ValueError('RealVisualPolicyIO requires the realman_transfer scene contract')
        self.config = config
        self.tracker = make_visual_tracker(config)
        self.observer = VisualPolicyObserver(config)

    def reset(self):
        self.tracker.reset()
        self.observer.reset()

    def ingest_frame(self, frame: RgbdFrame, *, reuse_detection=False):
        """加入已按实测标定变换到 Base 的对齐帧。时间戳与本体数据共用主机时钟。"""
        if not self.observer.needs_camera:
            return None
        if (frame.depth_m.shape != (self.config.vision_height, self.config.vision_width)
                or not np.allclose(frame.intrinsics, REALMAN_TABLETOP.camera_intrinsics, atol=.001, rtol=0)):
            raise ValueError('RGB-D stream does not match the calibrated D435 profile')
        if reuse_detection:
            measurement = self.tracker.measurement
            if (measurement is None or not self.tracker.visible
                    or self.tracker.last_capture != frame.timestamp or measurement.timestamp != frame.timestamp):
                raise ValueError('PPO 起始帧与当前检测未配对')
            # 策略以单帧开始，静止定位批次只用于核验，不提供初始速度。
            self.tracker.velocity.fill(0.)
            return measurement
        if self.tracker.last_capture is not None and frame.timestamp <= self.tracker.last_capture:
            raise ValueError('RGB-D frame timestamps must increase')
        return self.tracker.update(frame)

    def observation(self, sample: CartesianFeedback):
        """用完整、同域的本体读数和未过期的跟踪估计构造 29 维输入。"""
        if not isinstance(sample, CartesianFeedback):
            raise ValueError('Complete SI proprioception is required before real policy inference')
        open_gap = REALMAN_TABLETOP.gripper_measured_open_gap_m
        if not (0 <= sample.gripper_width_m <= open_gap and 0 <= sample.jaw_reference_m <= open_gap):
            raise ValueError('Real gripper telemetry must use the measured gap range in metres')
        visual = None
        if self.observer.needs_camera:
            capture = self.tracker.last_capture
            if capture is None or capture > sample.timestamp_s:
                raise ValueError('Policy observation requires an earlier RGB-D frame in the same clock domain')
            visual = self.tracker.state(sample.timestamp_s)
            if visual['expired']:
                raise ValueError('RGB-D target expired; acquire a new valid observation')
        observation = self.observer.observe(sample, visual)
        if self.observer.visual_state['expired']:
            raise ValueError('Measured jaw opening no longer supports the grasp estimate')
        return observation

    def decode_action(self, action, previous_jaw_reference_m=None):
        """将动作解释成 Base 增量和米制开口请求。请求需经独立的执行保护与人工确认。"""
        if (self.config.jaw_control == 'delta' and (previous_jaw_reference_m is None
                or not 0 <= previous_jaw_reference_m <= REALMAN_TABLETOP.gripper_measured_open_gap_m)):
            raise ValueError('Incremental jaw request requires a previous metric reference, not raw SDK feedback')
        return decode_cartesian_action(action, self.config, previous_jaw_reference_m)


class RealPPOShadow:
    """用同源编解码跑一个回合。参考和 IK 反馈由调用端实际提供。"""

    def __init__(self, checkpoint, *, cycle_tolerance_s, max_skipped_cycles=0, control_period_s=None, monitor=None):
        from ..rl.ppo_cartesian import load
        from realman_rl_simtoreal.rl.common.artifacts import cartesian_model_hashes as hashes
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
        self._monitor = monitor
        from ..simulation.physics.tabletop_model import TabletopModel

        scene = TabletopModel(self.config)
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
        from ..rl.common.inference import deterministic_action
        if self._ended:
            raise ValueError('影子回合已结束，重新定位后再运行')
        try:
            if not isinstance(sample, CartesianFeedback):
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
            if self._monitor is None:
                raw = deterministic_action(self.model, observation)
            else:
                raw = self._monitor.measure('inference', deterministic_action, self.model, observation)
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
