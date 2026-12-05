"""纯 PPO 回合仅传递策略输出，并保持人工确认、现场限界和故障止停。"""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from realman_rl_simtoreal.control.joint_path import find_observation_route, joint_edge_samples
from realman_rl_simtoreal.hardware.gripper_calibration import load_gripper_calibration
from realman_rl_simtoreal.deployment.ppo_grasp import ForceGripWindow, GraspSession, execute_ppo_grasp
from realman_rl_simtoreal.hardware.cartesian_servo import RealManCartesianServo, guard_cartesian_feedback
from realman_rl_simtoreal.hardware.communication import FeedbackCycle
from realman_rl_simtoreal.hardware import HardwareTimeout
from realman_rl_simtoreal.robot.state import GripperState
from realman_rl_simtoreal.hardware.safety import MotionLimits, MotionSafetyError, MotionSpeedMonitor
from realman_rl_simtoreal.paths import PROJECT_ROOT
from realman_rl_simtoreal.robot.state import CartesianFeedback


class PPOGraspOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.limits = MotionLimits((0., -.1, -.1), (.5, .1, .2), np.eye(4), 1, .005, .01, 5.)
        tcp = np.array([.3, 0., .04])
        self.sample = CartesianFeedback(2., tcp, np.zeros(3), .06, 0., .06, tcp, 1.)
        self.transport = Mock()
        self.transport.check_ready.return_value = dict(collision_stage=4, workspace_calibrated=True)
        self.transport.capture_confirmed_start.return_value = ('paired frame', self.sample, np.eye(3))
        self.transport.servo.advance.return_value = self.sample
        self.policy = Mock(checkpoint_sha256='test')
        self.policy.config = SimpleNamespace(control_period=.05, max_steps=1600)
        self.policy.calibration = SimpleNamespace(T_flange_tcp=np.eye(4))
        self.policy.start.return_value = dict(status='policy_request', cycle=0, scheduled_s=2.,
            action=[.25, 0., 0., -.1], sim_envelope_ik_candidate_base_m=[.3002, 0., .04], jaw_target_m=.05985)
        self.policy.step.return_value = dict(status='hold_estimated_requires_independent_confirmation', physical_success=None)

    def test_human_cancellation_precedes_capture_and_transmission(self):
        with self.assertRaisesRegex(MotionSafetyError, '未获人工确认'):
            execute_ppo_grasp(self.policy, self.transport, self.limits, lambda *_: False)
        self.transport.capture_confirmed_start.assert_not_called()
        self.transport.servo.advance.assert_not_called()

    def test_only_policy_requests_are_dispatched(self):
        confirm = Mock(return_value=True)
        result = execute_ppo_grasp(self.policy, self.transport, self.limits, confirm)
        self.assertEqual(confirm.call_args.args[0], 'ppo_grasp')
        self.assertEqual(confirm.call_args.args[1]['control_period_s'], .05)
        self.transport.servo.advance.assert_called_once_with(cycle=0, scheduled_s=2.,
            tcp_candidate_base_m=[.3002, 0., .04], jaw_target_m=.05985)
        self.transport.servo.stop_and_hold.assert_called_once_with(result['status'])
        self.assertIsNone(result['physical_success'])

    def test_workspace_rejection_sends_no_request(self):
        self.policy.start.return_value['sim_envelope_ik_candidate_base_m'] = [.7, 0., .04]
        with self.assertRaisesRegex(MotionSafetyError, '工作空间'):
            execute_ppo_grasp(self.policy, self.transport, self.limits, lambda *_: True)
        self.transport.servo.advance.assert_not_called()

    def test_ambiguous_transmission_failure_stops(self):
        self.transport.servo.advance.side_effect = TimeoutError('late receiver')
        with self.assertRaisesRegex(TimeoutError, 'late receiver'):
            execute_ppo_grasp(self.policy, self.transport, self.limits, lambda *_: True)
        self.transport.servo.stop_and_hold.assert_called_once_with('ppo_fault', fault=True)
        self.policy.step.assert_not_called()

    def stage_fixtures(self):
        target = np.array([.31, 0., .01])
        at_pregrasp = replace(self.sample, tcp_base_m=target, tcp_reference_base_m=target)
        self.transport.pregrasp_target = target
        self.transport.preview_reach.return_value = dict(pregrasp_tcp_base_m=target.tolist(),
                                                         cube_center_base_m=[.31, 0., -.02])
        self.transport.site = SimpleNamespace(motion=self.limits, geometry=SimpleNamespace(pregrasp_clearance_m=.02))
        self.transport.servo.is_settled.return_value = True
        self.transport.capture_lift_start.return_value = ('new frame', at_pregrasp, np.eye(3))
        self.transport.servo.advance.return_value = at_pregrasp
        self.transport.servo.feedback.cycle = 0
        self.transport.servo.feedback.scheduled_s = 2.
        self.policy.control_period_s = .1
        reach = Mock(checkpoint_sha256='separate reach', max_steps=3)
        reach.config = SimpleNamespace(initial_width=.06)
        reach.request.return_value = dict(raw_action=[1., 1., 1.], action=[1., 1., 1.],
                                          tcp_candidate_base_m=[.3002, 0., .04], jaw_target_m=.06)
        return reach, at_pregrasp

    def test_lift_receives_a_new_frame_only_after_reach_settles(self):
        reach, at_pregrasp = self.stage_fixtures()
        log = Mock()
        def confirm(action, details):
            self.transport.preview_reach.assert_called_once()
            self.transport.capture_confirmed_start.assert_not_called()
            self.assertEqual(action, 'ppo_grasp')
            self.assertEqual(details['pregrasp_tcp_base_m'], self.transport.pregrasp_target.tolist())
            return True

        result = execute_ppo_grasp(self.policy, self.transport, self.limits, confirm, reach=reach, log=log)
        self.transport.capture_confirmed_start.assert_called_once_with(self.transport.check_ready.return_value,
            reach_preview=self.transport.preview_reach.return_value)
        reach.request.assert_called_once_with(self.sample, self.transport.pregrasp_target)
        self.assertEqual(self.transport.servo.advance.call_args_list[0].kwargs['jaw_target_m'], .06)
        self.assertIs(self.policy.start.call_args.args[1], at_pregrasp)
        self.assertEqual(self.policy.start.call_args.args[0], 'new frame')
        self.assertEqual([call.args[0] for call in log.stage.call_args_list],
                         ['awaiting_ppo_confirmation', 'ppo_reach', 'pregrasp', 'ppo_lift'])
        self.assertEqual(result['ppo_reach_arrival']['error_m'], 0.)

    def test_rejected_target_precedes_confirmation_and_transmission(self):
        reach, _ = self.stage_fixtures()
        self.transport.preview_reach.side_effect = MotionSafetyError('夹持位超出现场范围')
        confirm = Mock(return_value=True)
        with self.assertRaisesRegex(MotionSafetyError, '夹持位'):
            execute_ppo_grasp(self.policy, self.transport, self.limits, confirm, reach=reach)
        confirm.assert_not_called()
        self.transport.capture_confirmed_start.assert_not_called()
        self.transport.servo.advance.assert_not_called()

    def test_reach_timeout_and_failed_handoff_both_prevent_lift(self):
        reach, _ = self.stage_fixtures()
        with self.subTest(error='outside reach budget'):
            self.transport.servo.feedback.cycle = reach.max_steps
            with self.assertRaisesRegex(HardwareTimeout, '预夹取位'):
                execute_ppo_grasp(self.policy, self.transport, self.limits, Mock(return_value=True), reach=reach)
            self.transport.capture_lift_start.assert_not_called()
            self.policy.start.assert_not_called()
        with self.subTest(error='stale pregrasp capture'):
            self.transport.servo.feedback.cycle = 0
            self.transport.capture_lift_start.side_effect = MotionSafetyError('预夹取复拍失败')
            with self.assertRaisesRegex(MotionSafetyError, '复拍失败'):
                execute_ppo_grasp(self.policy, self.transport, self.limits, Mock(return_value=True), reach=reach)
            self.policy.start.assert_not_called()
        self.assertEqual([call.args for call in self.transport.servo.stop_and_hold.call_args_list],
                         [('ppo_fault',), ('ppo_fault',)])


class TransportRegressionTests(unittest.TestCase):
    def test_jaw_position_can_finish_with_unchanged_encoder_inside_tolerance(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        transport._jaw_sent_at = 1.
        transport._jaw_before_command = SimpleNamespace(mode=2, opening_raw=436, timestamp_s=.98)
        transport._last_jaw = transport._jaw_before_command
        transport._jaw_command_direction = 'closing'
        transport._jaw_command_width_m = .03168
        transport._record = Mock()
        stopped = SimpleNamespace(mode=2, opening_raw=436, timestamp_s=1.31)
        self.assertFalse(transport._jaw_position_complete(stopped, .03211409))
        transport._last_jaw = SimpleNamespace(mode=2, opening_raw=436, timestamp_s=1.2)
        self.assertTrue(transport._jaw_position_complete(stopped, .03211409))
        self.assertFalse(transport._jaw_position_complete(stopped, .0325))
        self.assertFalse(transport._jaw_position_complete(SimpleNamespace(mode=4, opening_raw=436), .03211409))

    def test_continuous_grip_pauses_until_force_recovers_at_the_same_opening(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        transport._force_pick_at = 1.
        transport._grip_verified = False
        transport._grip_loss_at = None
        transport._record = Mock()
        transport.gripper_limits = SimpleNamespace(held_feedback_raw=(241, 264))
        transport.gripper = SimpleNamespace(has_grip=lambda jaw: jaw.mode == 6 and jaw.force_g >= 140)
        held = GripperState(True, True, 259, 144, 24, 6, 0, 1.5)
        rebuilding = replace(held, timestamp_s=1.6, mode=4, force_g=4)
        self.assertTrue(transport._check_grip_feedback(held))
        self.assertFalse(transport._check_grip_feedback(rebuilding))
        self.assertEqual(transport._grip_loss_at, rebuilding.timestamp_s)
        self.assertTrue(transport._check_grip_feedback(replace(held, timestamp_s=1.8)))
        self.assertIsNone(transport._grip_loss_at)
        self.assertFalse(transport._check_grip_feedback(replace(rebuilding, timestamp_s=1.9)))
        with self.assertRaisesRegex(MotionSafetyError, '持续力控夹持未恢复'):
            transport._check_grip_feedback(replace(rebuilding, timestamp_s=2.6))

    def test_jaw_stop_uses_idle_readback_independently_of_the_requested_gap(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        transport.arm = SimpleNamespace(timeout_ms=500)
        transport.gripper_limits = SimpleNamespace(completion_timeout_s=20.)
        transport._arm_sent, transport._jaw_sent = False, True
        transport._jaw_sent_at, transport._force_pick_at = 1., None
        transport.feedback = Mock()
        transport._record = Mock()
        transport._read_jaw = Mock(side_effect=[
            SimpleNamespace(mode=2, opening_raw=436, timestamp_s=1.26),
            SimpleNamespace(mode=2, opening_raw=435, timestamp_s=1.31),
            SimpleNamespace(mode=2, opening_raw=436, timestamp_s=1.38),
        ])
        with (patch('realman_rl_simtoreal.hardware.cartesian_servo.monotonic', return_value=1.25),
              patch('realman_rl_simtoreal.hardware.cartesian_servo.sleep')):
            transport.stop_and_hold('ppo_fault', fault=True)
        self.assertEqual([call.args[0] for call in transport._record.call_args_list],
                         ['stop_requested', 'jaw_stop_confirmed', 'stop_confirmed'])

    def test_idle_opening_mode_uses_measured_gap_before_accepting_handoff(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        transport._initial_width = .06
        transport._initial_gap_tolerance = .001
        transport.gaps = load_gripper_calibration(
            PROJECT_ROOT / 'configs/realman/calibration/gripper_gap.onsite_ppo.json')
        reopened = SimpleNamespace(mode=1, opening_raw=837)
        self.assertAlmostEqual(transport._initial_jaw_width(reopened), .06016, places=5)
        with self.assertRaisesRegex(MotionSafetyError, '60 mm'):
            transport._initial_jaw_width(SimpleNamespace(mode=5, opening_raw=837))
        with self.assertRaisesRegex(MotionSafetyError, '60 mm'):
            transport._initial_jaw_width(SimpleNamespace(mode=1, opening_raw=900))

    def test_submillimetre_readback_tolerance_only_applies_to_the_measured_floor(self):
        limits = MotionLimits((0., -.1, -.02755), (.5, .1, .2), np.eye(4), 1, .005, .01, 5.)
        actual = np.array([.322243125, -.021588664, -.027551696])
        target = np.array([.322450777, -.021600275, -.02740])
        sample = CartesianFeedback(1., actual, np.zeros(3), .035, 0., .035, target, 1.)
        guard_cartesian_feedback(sample, limits, check_speed=False)
        with self.assertRaisesRegex(MotionSafetyError, '已接受 TCP 参考'):
            guard_cartesian_feedback(replace(sample, tcp_reference_base_m=actual), limits, check_speed=False)
        with self.assertRaisesRegex(MotionSafetyError, '实测 TCP'):
            guard_cartesian_feedback(replace(sample, tcp_base_m=actual - [0., 0., .0002]), limits, check_speed=False)

    def test_settled_segment_accepts_small_tracking_error_after_stationary_readback(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        transport._monitor = Mock()
        limits = MotionLimits((0., -.1, -.02755), (.5, .1, .2), np.eye(4), 1, .005, .01, 5.)
        transport.limits = limits
        transport._record = Mock()
        actual = np.array([.322243125, -.021588664, -.027551696])
        target = np.array([.322450777, -.021600275, -.02740])
        transport._pending = (actual + [0., 0., .0001], target, np.zeros(6), 0.)
        transport._last_trajectory = 0
        last_flange = np.eye(4)
        last_flange[:3, 3] = actual
        transport._last_arm = SimpleNamespace(T_base_flange=last_flange)
        with patch('realman_rl_simtoreal.hardware.cartesian_servo.monotonic', return_value=.20):
            transport._check_pending_arm(actual, 0)
            self.assertIsNotNone(transport._pending)
        with patch('realman_rl_simtoreal.hardware.cartesian_servo.monotonic', return_value=.35):
            transport._check_pending_arm(actual, 0)
            self.assertIsNotNone(transport._pending)  # About 0.257 mm from the target.
            closer = actual + [.00002, 0., 0.]
            transport._check_pending_arm(closer, 0)
        self.assertIsNone(transport._pending)
        self.assertEqual(transport._monitor.note.call_args.args, ('arm_arrived',))

    def test_confirmation_keeps_the_displayed_reach_goal_and_rejects_target_changes(self):
        transport = GraspSession.__new__(GraspSession)
        transport.arm = Mock()
        transport.servo = Mock()
        transport.site = SimpleNamespace(geometry=SimpleNamespace(max_target_shift_m=.003))
        transport.pregrasp_target = None
        preview = dict(cube_center_base_m=[.329, -.022, -.030], pregrasp_tcp_base_m=[.329, -.022, -.00605])
        transport._capture_start = Mock()
        with patch('realman_rl_simtoreal.deployment.ppo_grasp.require_grip_plus'):
            transport._capture_start.return_value = (None, None, dict(final_cube_center_base_m=[.329, -.026, -.030]))
            with self.assertRaisesRegex(MotionSafetyError, '确认期间方块中心偏移'):
                transport.capture_confirmed_start({'collision_stage': 4}, reach_preview=preview)
            transport.servo.hold_jaw_above.assert_not_called()
            transport._capture_start.return_value = (None, None, dict(final_cube_center_base_m=[.329, -.0225, -.030]))
            transport.capture_confirmed_start({'collision_stage': 4}, reach_preview=preview)
        np.testing.assert_array_equal(transport.pregrasp_target, preview['pregrasp_tcp_base_m'])
        transport.servo.hold_jaw_above.assert_called_once_with(preview['pregrasp_tcp_base_m'][2])

    def test_feedback_timeout_discards_old_reply_and_waits_for_fresh_slot(self):
        record = Mock()
        feedback = FeedbackCycle(Mock(), 100, period_s=.1, tolerance_s=.02, max_skipped_cycles=1, record=record)
        feedback.start(0.)
        jaw = Mock(side_effect=(HardwareTimeout('read timeout'), 'late', 'current'))
        t = [0.]

        def wait(seconds):
            t[0] += seconds

        def read_sample(*, ik_fraction, release_s, cycle):
            if release_s == .1:
                feedback.read('jaw', jaw)
            self.assertEqual(jaw.call_count, 3)
            self.assertEqual(ik_fraction, 0.)
            self.assertEqual(cycle, 2)
            return ('fresh', None)

        with (patch('realman_rl_simtoreal.hardware.communication.monotonic', side_effect=lambda: t[0]),
              patch('realman_rl_simtoreal.hardware.communication.sleep', side_effect=wait)):
            self.assertEqual(feedback.read_next(read_sample, .02, 1.), 'fresh')
        self.assertEqual(feedback.cycle, 2)
        self.assertEqual(feedback.skipped_cycles, 1)
        self.assertEqual([call.args[0] for call in record.call_args_list],
                         ['feedback_missed', 'feedback_resynchronized'])

    def test_speed_window_tolerates_poll_jitter_but_blocks_sustained_overspeed(self):
        speed = MotionSpeedMonitor(.005, 10.)

        def sample(t, x):
            state = SimpleNamespace(request_start_s=t, request_end_s=t+.003, timestamp_s=t+.0015,
                                    joint_deg=np.zeros(6))
            speed.observe(state, np.array([x, 0., 0.]))

        sample(0., 0.)
        sample(.02, .0002)  # A 10 mm/s two-sample estimate within the position/time uncertainty.
        sample(.13, .00055)
        with self.assertRaisesRegex(MotionSafetyError, '线速度'):
            sample(.26, .0018)

    def test_joint_planner_routes_around_collision_from_a_nonzero_start(self):
        start, goal = np.array([-.7, 0.]), np.array([.7, 0.])
        bounds = np.ones(2)

        def edge_is_safe(a, b):
            samples = joint_edge_samples(a, b, .02)
            return np.all(np.linalg.norm(samples, axis=1) >= .25)

        mode, route = find_observation_route(start, goal, -bounds, bounds, edge_is_safe)
        self.assertEqual(mode, 'rrt_connect')
        self.assertGreater(len(route), 1)
        self.assertTrue(all(edge_is_safe(a, b) for a, b in zip([start, *route], route)))
        np.testing.assert_array_equal(route[-1], goal)

    def test_force_pick_requires_pregrasp_handoff_and_calibrated_closing_feedback(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        transport._record = None
        transport._reach_floor_m = None
        transport._grip_verified = False
        transport._force_pick_at = None
        transport._grip_loss_at = None
        transport._width_m = .022
        transport._force_grip_gate = None
        transport.gripper_limits = SimpleNamespace(empty_closed_feedback_raw=-2, completion_timeout_s=5)
        transport.gripper = Mock()
        transport.gripper.has_grip.return_value = False
        grasp_tcp = np.array([.32, 0., -.026])
        self.assertFalse(transport._requires_force_pick(grasp_tcp, .019))
        transport.enable_grasp(ForceGripWindow(np.array([.32, 0.]), .02, -.026, .003))
        self.assertFalse(transport._requires_force_pick(np.array([.32, 0., -.006]), .019))
        self.assertFalse(transport._requires_force_pick(grasp_tcp, .03))
        self.assertTrue(transport._requires_force_pick(grasp_tcp, .019))
        transport.hold_jaw_above(-.006)
        self.assertFalse(transport._requires_force_pick(grasp_tcp, .019))
        transport.enable_grasp(ForceGripWindow(np.array([.32, 0.]), .02, -.026, .003))
        transport._force_pick_at = 1.
        empty = SimpleNamespace(mode=2, opening_raw=-2, timestamp_s=1.2)
        with self.assertRaisesRegex(MotionSafetyError, '方块未夹住'):
            transport._check_grip_feedback(empty)
        transport.gripper.has_grip.return_value = True
        held = SimpleNamespace(mode=6, opening_raw=250, force_g=150, timestamp_s=1.5)
        transport._check_grip_feedback(held)
        self.assertTrue(transport._grip_verified)
        self.assertIsNone(transport._force_pick_at)
        self.assertFalse(transport._requires_force_pick(grasp_tcp, .019))


if __name__ == '__main__':
    unittest.main()
