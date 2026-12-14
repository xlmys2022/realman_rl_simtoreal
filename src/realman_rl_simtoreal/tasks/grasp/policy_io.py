"""桌面策略的无设备编解码。米制本体数据与 RGB-D 跟踪状态都由调用端提供。"""

import numpy as np

from ...robot.perception.calibration import DEFAULT_CALIBRATION, load_calibration
from ...robot.model.gripper import MAX_WIDTH
from ...robot.model.state import CartesianFeedback
from ...robot.model.realman_config import REALMAN_TABLETOP
from ...robot.perception.rgbd import OrangeCubeDetector, UprightCubeDetector, VisualTracker
from ...robot.control.cartesian import CartesianActionRequest, limit_tcp_request
from ...robot.model.observation_poses import REALMAN_TRANSFER_PROFILE


# v4 checkpoint 固定的开口归一化尺度，取自原仿真夹爪可达间距。
JAW_WIDTH_SCALE_M = .06621735660659232
ACTION_CONTRACT = dict(name='world_tcp_delta_and_absolute_jaw_v1', shape=4,
                       components=['delta_x', 'delta_y', 'delta_z', 'absolute_gripper_opening'])
POSE_ACTION_CONTRACT = dict(name='world_tcp_pose_delta_and_absolute_jaw_v1', shape=7,
                            components=['delta_x', 'delta_y', 'delta_z', 'delta_rx', 'delta_ry', 'delta_rz',
                                        'absolute_gripper_opening'])
DELTA_JAW_ACTION_CONTRACT = dict(name='world_tcp_delta_and_incremental_jaw_v1', shape=4,
                                components=['delta_x', 'delta_y', 'delta_z', 'delta_gripper_opening'])
POSE_DELTA_JAW_ACTION_CONTRACT = dict(name='world_tcp_pose_delta_and_incremental_jaw_v1', shape=7,
                                     components=['delta_x', 'delta_y', 'delta_z', 'delta_rx', 'delta_ry', 'delta_rz',
                                                 'delta_gripper_opening'])
VISION_OBSERVATION_FIELDS = (
    ('tcp_base_relative', 3), ('tcp_velocity', 3), ('rgbd_object_tcp_relative', 3), ('rgbd_goal_object_relative', 3),
    ('rgbd_object_velocity', 3), ('rgbd_surface_normal', 3), ('gripper_width_velocity_reference', 3),
    ('visual_grip_confidence', 1), ('rgbd_detection_confidence', 1), ('rgbd_measurement_age', 1),
    ('visual_hold_progress', 1), ('cartesian_tracking_error', 3), ('ik_fraction', 1),
)
VISION_CONTRACT = dict(name='wrist_rgbd_hsv_cube_v4',
    object_source='aligned_rgb_depth_and_calibration', mask='opencv_rgb_to_hsv_inrange',
    geometry_prior='upright_cube_with_configured_edge_length',
    object_pose_truth=False, object_velocity_truth=False, contact_force_observations=False,
    privileged_hold_progress=False, completion_source='camera_visual_hold_with_settling_margin',
    neural_control='zero_anchored_cartesian_network', privileged_reward_and_success_audit=True)


OBSERVATION_FIELDS=(
    ('tcp_base_relative',3),('tcp_velocity',3),('object_tcp_relative',3),('goal_object_relative',3),
    ('object_velocity',3),('object_angular_velocity',3),('gripper_width_velocity_reference',3),
    ('pad_and_support_forces',3),('hold_progress',1),('cartesian_tracking_error',3),('ik_fraction',1))
POSE_OBSERVATION_FIELDS=OBSERVATION_FIELDS+(
    ('grasp_orientation_error',3),('tcp_angular_velocity',3),('angular_tracking_error',3))


def observation_fields(config):
    """返回当前模式按顺序排列的观测字段及维度。"""
    if config.observation_source=='rgbd_hsv':
        return VISION_OBSERVATION_FIELDS+POSE_OBSERVATION_FIELDS[-3:] if config.uses_orientation_actions else VISION_OBSERVATION_FIELDS
    return POSE_OBSERVATION_FIELDS if config.uses_orientation_actions else OBSERVATION_FIELDS


def encode_state_observation(info, base_position, goal, width_speed, jaw_reference, hold_progress,
                             tcp_reference, ik_fraction, with_orientation):
    """编码原真值观测。位置输入为世界系 m，输出各通道按原 checkpoint 尺度排列。"""
    tcp = np.asarray(info['tcp_position_m'])
    position = np.asarray(info['object_position_m'])
    value = np.concatenate([
        (tcp-base_position)/.5, np.asarray(info['tcp_velocity_m_s'])/.05,
        (position-tcp)/.05, (goal-position)/.05,
        np.asarray(info['object_velocity_m_s'])/.05, np.asarray(info['object_angular_velocity_rad_s'])/.1,
        [info['gripper_width_m']/MAX_WIDTH, width_speed/.04, jaw_reference/MAX_WIDTH],
        np.asarray(info['contact_forces_n'])/np.array([.2,.2,.1]), [hold_progress],
        (tcp_reference-tcp)/.01, [ik_fraction],
    ]).astype(np.float32)
    value[6:12] = np.arcsinh(value[6:12]*5)
    if with_orientation:
        value = np.r_[value, np.asarray(info['grasp_orientation_error_vector'])/np.pi,
                      np.asarray(info['tcp_angular_velocity_rad_s'])/.5,
                      np.asarray(info['angular_tracking_error'])/.05].astype(np.float32)
    return value


def vision_contract(config):
    if config.scene_profile != REALMAN_TRANSFER_PROFILE:
        return VISION_CONTRACT
    calibration = load_calibration(config.hand_eye_file or DEFAULT_CALIBRATION)
    contract = dict(VISION_CONTRACT, name='realman_d435_upright_cube_v1',
                encoder=VISION_CONTRACT['name'], estimator='upright_top_surface',
                simulated_depth_unit_m=REALMAN_TABLETOP.depth_unit_m, calibration_sha256=calibration.checksum())
    if config.vision_estimator == 'near_faces':
        contract.update(name='realman_d435_near_faces_cube_v2',
                        estimator='near_face_extents_with_measured_top_normal',
                        top_normal_z_limits=[.90, .998])
    if config.vision_lift_margin_m:
        contract['visual_lift_margin_m'] = config.vision_lift_margin_m
    if config.vision_initial_only:
        contract.update(name='realman_d435_initial_cube_v1',
                        capture='initial_only',
                        object_source='initial_rgbd_then_encoder_supported_tcp_displacement',
                        completion_source='encoder_and_tcp_hold_with_settling_margin',
                        age_source='latest_object_estimate_not_elapsed_camera_time')
    return contract


def make_visual_tracker(config):
    """两端共用检测算法、标定阈值和观测时限。"""
    near_faces = config.vision_estimator == 'near_faces'
    use_top = config.scene_profile == REALMAN_TRANSFER_PROFILE and not near_faces
    detector = UprightCubeDetector if use_top else OrangeCubeDetector
    return VisualTracker(detector(edge_m=config.vision_cube_size, hsv_low=config.vision_hsv_low,
                                  hsv_high=config.vision_hsv_high, compensate_tilt=near_faces),
                         timeout=config.vision_timeout)


def action_contract(config):
    """返回 checkpoint 使用的动作维度和语义。"""
    if config.jaw_control == 'delta':
        contract = POSE_DELTA_JAW_ACTION_CONTRACT if config.uses_orientation_actions else DELTA_JAW_ACTION_CONTRACT
    else:
        contract = POSE_ACTION_CONTRACT if config.uses_orientation_actions else ACTION_CONTRACT
    if config.scene_profile != REALMAN_TRANSFER_PROFILE:
        return contract
    return dict(contract, name=contract['name'].replace('world_', 'base_', 1),
                translation_frame='Base', control_period_s=config.control_period,
                max_request_speed_m_s=config.tcp_request_speed_limit_m_s,
                jaw_width_scale_m=JAW_WIDTH_SCALE_M)


def decode_cartesian_action(action, config, previous_jaw_reference_m):
    """解码归一化策略输出。增量夹爪模式要求提供上一开口参考的米值。"""
    action = np.asarray(action, dtype=np.float32)
    shape = (7 if config.uses_orientation_actions else 4,)
    if action.shape != shape or not np.isfinite(action).all() or np.any(abs(action) > 1):
        raise ValueError('A finite normalized Cartesian action matching the selected control mode is required')
    if config.jaw_control == 'delta':
        if previous_jaw_reference_m is None or not np.isfinite(previous_jaw_reference_m) or previous_jaw_reference_m < 0:
            raise ValueError('Incremental jaw control requires an explicit previous reference in metres')
        width = float(np.clip(previous_jaw_reference_m + action[-1] * config.jaw_delta_scale,
                              config.jaw_margin, JAW_WIDTH_SCALE_M - config.jaw_margin))
    else:
        width = float((action[-1] + 1) * JAW_WIDTH_SCALE_M / 2)
    nominal = action[:3] * config.action_scale * np.asarray(config.axis_scale)
    translation = limit_tcp_request(nominal, speed_limit_m_s=config.tcp_request_speed_limit_m_s,
                                    control_period_s=config.control_period)
    rotation = action[3:6] * config.rotation_action_scale if config.uses_orientation_actions else None
    return CartesianActionRequest(translation, width, rotation)


def visual_grip_and_hold(visual, offset, goal_error, *, width, jaw_reference, cube_size,
                         timeout, previous_grip, previous_hold, dt, grip_contact=None):
    """由视觉估计和本体量更新夹持置信度与保持时间（秒）。"""
    enclosure = np.exp(-(np.linalg.norm(offset[:2])/.006)**2-(max(0., abs(offset[2]+.003)-.012)/.01)**2)
    aperture = np.exp(-((width-cube_size)/.004)**2)
    compression = (np.clip((width-jaw_reference-.010)/.010, 0, 1)
                   if grip_contact is None else float(grip_contact))
    measured_grip = float(enclosure*aperture*compression*visual['confidence'])
    alpha = 1-np.exp(-dt/.08) if dt else 1.
    grip = previous_grip
    grip += alpha*(measured_grip-grip)
    stable = (visual['visible'] and visual['age'] <= timeout
              and np.linalg.norm(goal_error[:2]) < .003 and abs(goal_error[2]) < .001
              and np.linalg.norm(visual['velocity_m_s']) < .0015 and grip > .5 and grip_contact is not False)
    hold = previous_hold+dt if stable else 0.
    return grip, hold


def encode_visual_observation(tcp, tcp_velocity, offset, goal_error, visual, *, width, width_speed,
                              jaw_reference, grip, hold, timeout, hold_required, tracking_error, ik_fraction):
    """按既有顺序和尺度编码 29 个视觉控制通道，输出 float32。"""
    return np.concatenate([tcp/.5, tcp_velocity/.05,
        np.arcsinh(offset/.01), np.arcsinh(goal_error/.01), visual['velocity_m_s']/.05, visual['normal'],
        [width/JAW_WIDTH_SCALE_M, width_speed/.04, jaw_reference/JAW_WIDTH_SCALE_M],
        [grip, visual['confidence'], min(visual['age']/timeout, 2.)],
        [min(hold/hold_required, 1.)], tracking_error/.01, [ik_fraction]]).astype(np.float32)


class VisualPolicyObserver:
    """两端共用首帧目标、物体估计、夹持置信度和保持时间。"""

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.goal_base_m = None
        self.last_timestamp_s = None
        self.grip = 0.
        self.hold_s = 0.
        self.visual_state = None
        self.initial_detection = None
        self.grasp_tcp_m = None

    @property
    def needs_camera(self):
        return not self.config.vision_initial_only or self.initial_detection is None

    def observe(self, sample: CartesianFeedback, visual):
        if self.config.vision_initial_only:
            if self.initial_detection is None:
                if visual is None or not visual['visible'] or visual['expired']:
                    raise ValueError('Initial-only policy requires a fresh, detected RGB-D cube')
                self.initial_detection = visual
            else:
                if (self.visual_state['expired'] or
                        sample.timestamp_s-self.last_timestamp_s > self.config.vision_timeout):
                    raise ValueError('Initial-only estimate interrupted; reset and detect the cube again')
                # 接触前使用起始测量。确认夹持后，只根据实测 TCP 位移
                # 推算方块中心，保持原始相对偏移。该假设无法检测夹指中的隐蔽滑移。
                position = self.initial_detection['position_m']
                velocity = np.zeros(3)
                if self.grasp_tcp_m is not None:
                    position = position + (sample.tcp_base_m-self.grasp_tcp_m)
                    velocity = sample.tcp_velocity_base_m_s
                visual = dict(self.initial_detection, position_m=position, velocity_m_s=velocity, age=0.,
                              object_estimate_source='tcp_with_grip' if self.grasp_tcp_m is not None else 'initial_rgbd')
        value, self.goal_base_m, self.grip, self.hold_s = advance_visual_observation(
            self.config, sample, visual, goal_base_m=self.goal_base_m, previous_time_s=self.last_timestamp_s,
            grip=self.grip, hold_s=self.hold_s)
        if self.config.vision_initial_only:
            if self.grasp_tcp_m is None and self.grip > .5:
                self.grasp_tcp_m = sample.tcp_base_m.copy()
            elif self.grasp_tcp_m is not None and self.grip < .3 and sample.grip_contact is None:
                # 真机传输层处理暂时的持力下降，代理估计则在丢失夹持后结束。
                visual = dict(visual, expired=True, visible=False)
        self.visual_state = visual
        self.last_timestamp_s = sample.timestamp_s
        return value


def advance_visual_observation(config, sample, visual, *, goal_base_m, previous_time_s, grip, hold_s):
    """共用两端的首帧目标、视觉保持逻辑和编码，回传本周期的观测与状态。"""
    dt = 0. if previous_time_s is None else sample.timestamp_s - previous_time_s
    if dt < 0:
        raise ValueError('Policy observation timestamps must be monotonic')
    position = visual['position_m']
    if goal_base_m is None:
        # 目标取中心高度，少量余量给倾斜后更低的方块底角。独立物理验收照原条件执行。
        goal_base_m = position + np.array([0., 0., config.lift_height + config.vision_lift_margin_m])
    offset = position - sample.tcp_base_m
    goal_error = goal_base_m - position
    grip, hold_s = visual_grip_and_hold(visual, offset, goal_error,
        width=sample.gripper_width_m, jaw_reference=sample.jaw_reference_m,
        cube_size=config.vision_cube_size, timeout=config.vision_timeout,
        previous_grip=grip, previous_hold=hold_s, dt=dt, grip_contact=sample.grip_contact)
    value = encode_visual_observation(sample.tcp_base_m, sample.tcp_velocity_base_m_s, offset, goal_error, visual,
        width=sample.gripper_width_m, width_speed=sample.gripper_width_velocity_m_s,
        jaw_reference=sample.jaw_reference_m, grip=grip, hold=hold_s, timeout=config.vision_timeout,
        hold_required=config.hold_seconds+config.vision_hold_margin,
        tracking_error=sample.tcp_reference_base_m-sample.tcp_base_m, ik_fraction=sample.ik_fraction)
    return value, goal_base_m, grip, hold_s
