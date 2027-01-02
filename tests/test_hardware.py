import copy
import json
import unittest
from contextlib import ExitStack
from ctypes import Structure, c_int
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from realman_rl_simtoreal import REALMAN_HARDWARE, ROOT
from realman_rl_simtoreal.control import CartesianFeedback, GripperState, find_observation_route, joint_edge_samples
from realman_rl_simtoreal.deployment import ForceGripWindow, GraspSession, execute_ppo_grasp
from realman_rl_simtoreal.hardware import HardwareError, HardwareTimeout
from realman_rl_simtoreal.hardware.arm import RealManArm
from realman_rl_simtoreal.hardware.gripper import RealManGripper, load_gripper_calibration
from realman_rl_simtoreal.hardware.safety import GripperLimits, MotionLimits, MotionSafetyError, MotionSpeedMonitor
from realman_rl_simtoreal.hardware.servo import FeedbackCycle, RealManCartesianServo, guard_cartesian_feedback
from realman_rl_simtoreal.lift import JAW_WIDTH_SCALE_M
from realman_rl_simtoreal.vision import CalibrationError


class RobotInfo(Structure):
    _fields_ = [(name, c_int) for name in ("arm_model", "force_type", "arm_dof", "robot_controller_version")]


class ArmTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.handle = object()
        self.client.rm_create_robot_arm.return_value = SimpleNamespace(id=1)
        self.client.rm_delete_robot_arm.return_value = 0
        self.client.rm_get_arm_run_mode.return_value = (0, 1)
        self.client.rm_get_current_work_frame.return_value = (0, {"name": "Base", "pose": [0] * 6})
        self.client.rm_get_current_tool_frame.return_value = (0, {"name": "Arm_Tip", "pose": [0] * 6})
        dh = SimpleNamespace(**REALMAN_HARDWARE.controller_dh)
        self.client.rm_get_DH_data.return_value = (
            0,
            dict(a=dh.a_m, d=dh.d_m, alpha=dh.alpha_deg, offset=dh.offset_deg),
        )
        self.client.rm_get_current_arm_state.return_value = (
            0,
            {"joint": [0] * 6, "pose": [-0.017, 0.0, 1.0892, 0.0, 0.0, 0.0], "err": {"err_len": 1, "err": ["0"]}},
        )
        self.client.rm_get_gripper_state.return_value = (
            0,
            {
                "status": 1,
                "enable_state": 1,
                "actpos": 421,
                "current_force": 90,
                "temperature": 25,
                "mode": 3,
                "error": 0,
            },
        )
        self.client.rm_get_joint_min_pos.return_value = (0, REALMAN_HARDWARE.joint_min_deg)
        self.client.rm_get_joint_max_pos.return_value = (0, REALMAN_HARDWARE.joint_max_deg)
        self.client.rm_get_arm_max_line_speed.return_value = (0, 0.5)
        self.client.rm_get_collision_stage.return_value = (0, 4)
        self.client.rm_get_tool_voltage.return_value = (0, 3)
        self.client.rm_get_arm_current_trajectory.return_value = {"return_code": 0, "trajectory_type": 0}
        self.client.rm_movel.return_value = 0
        self.client.rm_set_arm_stop.return_value = 0
        self.client.rm_set_gripper_release.return_value = 0
        self.client.rm_set_gripper_pick.return_value = 0
        self.confirm = Mock(return_value=True)
        self.robot_model = 3

        def identify(_handle, ptr):
            info = ptr._obj
            info.arm_model = self.robot_model
            info.force_type = info.robot_controller_version = 3
            info.arm_dof = 6
            return 0

        sdk = SimpleNamespace(
            RoboticArm=Mock(return_value=self.client),
            rm_robot_info_t=RobotInfo,
            rm_get_robot_info=identify,
            rm_force_type_e=SimpleNamespace(RM_MODEL_RM_ISF_E=3),
        )
        sdk_patch = patch("realman_rl_simtoreal.hardware.arm._load_sdk", return_value=sdk)
        sdk_patch.start()
        self.addCleanup(sdk_patch.stop)

        tcp = np.eye(4)
        tcp[2, 3] = 0.1
        self.limits = MotionLimits((-0.10, -0.10, 1.10), (0.10, 0.10, 1.30), tcp, 10, 0.025, 0.02, 0.5)
        self.gripper_limits = GripperLimits(30, 40, 120, (998, 1002), (239, 243), -2, (70, 200), 0.5)
        self.target = np.array([-0.012, 0.0, 1.1892])

    def arm(self, *, motion=False, limits=None):
        return RealManArm(
            "192.0.2.1",
            timeout_ms=180,
            enable_motion=motion,
            limits=limits if limits is not None else self.limits,
            confirm=self.confirm,
        )

    def test_read_only_returns_live_dh_flange_gripper_and_time(self):
        with self.arm() as arm:
            self.assertEqual(arm.identity["model"], "RML63II-6FB")
            state = arm.read_state()
            self.assertEqual(arm.read_tool_voltage(), 24)
            np.testing.assert_allclose(state.T_base_flange[:3, 3], [-0.017, 0, 1.0892], atol=1e-9)
            np.testing.assert_allclose(state.T_base_flange[:3, :3], np.eye(3), atol=1e-9)
            self.assertLessEqual(state.request_start_s, state.timestamp_s)
            self.assertLessEqual(state.timestamp_s, state.request_end_s)
            gripper = RealManGripper(arm).read_state()
            self.assertTrue(gripper.online)
            self.assertEqual(gripper.opening_raw, 421)
            self.assertGreaterEqual(gripper.timestamp_s, state.timestamp_s)
            with self.assertRaises(MotionSafetyError):
                arm.require_motion_enabled()
            with self.assertRaises(MotionSafetyError):
                RealManGripper(arm, limits=self.gripper_limits).prepare_position(800, reached=lambda row: False)
        self.client.rm_set_timeout.assert_called_once_with(180)
        self.client.rm_movel.assert_not_called()
        self.client.rm_set_arm_stop.assert_not_called()
        self.client.rm_set_gripper_release.assert_not_called()
        self.client.rm_set_tool_voltage.assert_not_called()
        self.confirm.assert_not_called()
        self.client.rm_delete_robot_arm.assert_called_once()

    def test_wrong_model_and_wrong_run_mode_close_the_handle(self):
        self.robot_model = 4
        with self.assertRaisesRegex(HardwareError, "构型不匹配"), self.arm():
            self.fail("Unexpected valid connection")
        self.robot_model = 3
        self.client.rm_get_arm_run_mode.return_value = (0, 0)
        with self.assertRaisesRegex(HardwareError, "真实模式"), self.arm():
            self.fail("Unexpected valid connection")
        self.assertEqual(self.client.rm_delete_robot_arm.call_count, 2)
        self.client.rm_movel.assert_not_called()
        self.client.rm_set_arm_stop.assert_not_called()

    def test_read_timeout_never_sends_stop(self):
        self.client.rm_get_current_arm_state.return_value = (-2, {})
        with self.assertRaises(HardwareTimeout), self.arm() as arm:
            arm.read_state()
        self.client.rm_set_arm_stop.assert_not_called()
        self.client.rm_delete_robot_arm.assert_called_once()

    def test_cartesian_cycle_serializes_devices_and_never_resends_an_ambiguous_move(self):
        origin = np.array([-0.017, 0.0, 1.1892])
        self.client.rm_get_current_tool_frame.return_value = (
            0,
            {'name': 'Grip_plus', 'pose': [0.0, 0.0, 0.1, 0.0, 0.0, 0.0]},
        )
        self.client.rm_get_current_arm_state.return_value[1]['pose'] = [*origin, 0.0, 0.0, 0.0]
        self.client.rm_set_gripper_position.return_value = 0
        model = SimpleNamespace(
            table_height=0.0,
            base_position=np.zeros(3),
            segment_rejection=lambda *_: None,
            kinematics=SimpleNamespace(
                fk=lambda _: (origin, np.eye(3)),
                solve_ik=lambda *args, **kwargs: SimpleNamespace(success=True, q=np.zeros(6)),
            ),
        )
        gaps = SimpleNamespace(
            path='fixture',
            opening_uses_closing=False,
            gap_from_feedback=lambda *_: 0.06,
            command_for_gap=lambda *_: 400,
            gap_from_command=lambda *_: 0.058,
        )
        for ack in (0, -2):
            with self.subTest(ack=ack), ExitStack() as stack:
                self.client.reset_mock()
                self.client.rm_movel.return_value = ack
                clock = [1.0]

                def wait(seconds):
                    clock[0] += seconds

                def query(method):
                    clock[0] += 0.002
                    return method.return_value

                for module in ('arm', 'gripper', 'servo'):
                    stack.enter_context(patch(f'realman_rl_simtoreal.hardware.{module}.monotonic', lambda: clock[0]))
                stack.enter_context(patch('realman_rl_simtoreal.hardware.servo.sleep', wait))
                for name in ('rm_get_current_arm_state', 'rm_get_gripper_state', 'rm_get_arm_current_trajectory'):
                    method = getattr(self.client, name)
                    method.side_effect = lambda call=method: query(call)

                record = Mock()
                arm = stack.enter_context(self.arm(motion=True))
                servo = RealManCartesianServo(
                    arm,
                    self.limits,
                    self.gripper_limits,
                    3,
                    gaps,
                    model,
                    table_z_m=0.0,
                    period_s=0.1,
                    tolerance_s=0.02,
                    max_skipped_cycles=1,
                    reference_period_s=0.05,
                    request_speed_m_s=0.005,
                    joint_step_rad=0.01,
                    initial_width_m=0.06,
                    initial_gap_tolerance_m=0.001,
                    jaw_margin_m=0.001,
                    jaw_step_m=0.003,
                    record=record,
                )
                live = arm.motion_snapshot()
                servo.preflight(live)
                sample, _, _ = servo.read_initial(live)
                servo.start_clock(sample)
                self.client.mock_calls.clear()
                target = origin + [0.00009, 0.0, 0.0]
                request = dict(
                    cycle=0, scheduled_s=sample.timestamp_s, tcp_candidate_base_m=target, jaw_target_m=0.058
                )
                if ack == 0:
                    feedback = servo.advance(**request)
                    np.testing.assert_array_equal(feedback.tcp_reference_base_m, target)
                    np.testing.assert_allclose(feedback.tcp_base_m, origin, atol=1e-12)
                    sdk_calls = [call[0] for call in self.client.mock_calls]
                    self.assertEqual(
                        sdk_calls[:5],
                        [
                            'rm_movel',
                            'rm_set_gripper_position',
                            'rm_get_current_arm_state',
                            'rm_get_gripper_state',
                            'rm_get_arm_current_trajectory',
                        ],
                    )
                    self.client.rm_set_gripper_position.assert_called_once_with(400, False, 1)
                    feedback_row = record.call_args.kwargs
                    self.assertEqual(feedback_row['cycle'], 1)
                    self.assertEqual(feedback_row['tcp_delta_base_m'], [0.0, 0.0, 0.0])
                else:
                    with self.assertRaises(HardwareTimeout):
                        servo.advance(**request)
                    servo.stop_and_hold('test_fault', fault=True)
                    self.client.rm_set_arm_stop.assert_called_once_with()
                    self.client.rm_set_gripper_position.assert_not_called()
                self.client.rm_movel.assert_called_once_with([*target, 0.0, 0.0, 0.0], 3, 0, 0, 0)

    def test_enabling_motion_requires_site_limits(self):
        with self.assertRaisesRegex(ValueError, "MotionLimits"):
            RealManArm("192.0.2.1", enable_motion=True)

    def test_sdk_observer_failure_does_not_retry_or_replace_a_call(self):
        observer = Mock()
        observer.begin.side_effect = [RuntimeError('start event failed'), *range(1, 40)]
        observer.end.side_effect = RuntimeError('end event failed')
        observer.close.side_effect = RuntimeError('cleanup failed')
        failure = OSError('SDK call failed')
        self.client.rm_get_gripper_state.side_effect = failure
        with patch('realman_rl_simtoreal.hardware.arm._load_observer', return_value=observer):
            with self.arm() as arm:
                with self.assertRaises(OSError) as caught:
                    RealManGripper(arm).read_state()
        self.assertIs(caught.exception, failure)
        self.client.rm_create_robot_arm.assert_called_once()
        self.client.rm_get_gripper_state.assert_called_once()
        self.client.rm_delete_robot_arm.assert_called_once()

    def test_collision_disabled_prevents_start(self):
        with self.arm(motion=True) as arm:
            self.client.rm_get_collision_stage.return_value = (0, 0)
            with self.assertRaisesRegex(MotionSafetyError, '碰撞防护关闭'):
                arm.motion_snapshot()
        self.client.rm_movel.assert_not_called()

    def test_jaw_requires_explicit_confirmation(self):
        with RealManArm("192.0.2.1", enable_motion=True, limits=self.limits) as arm:
            with self.assertRaisesRegex(MotionSafetyError, '未获人工确认'):
                RealManGripper(arm, limits=self.gripper_limits).prepare_position(800, reached=lambda row: False)
        self.client.rm_set_gripper_position.assert_not_called()


class GripperCalibrationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "gripper.json"
        # 合成数据仅用于测试单位、双向回差及两种原始量的独立性。
        self.data = {
            "schema_version": 1,
            "gripper_model": "EG2-4C2",
            "source": {"type": "field_measurement", "record": "unit test fixture"},
            "samples": {
                "opening": [
                    {"gap_m": 0.001, "feedback_raw": -2, "command_raw": 1},
                    {"gap_m": 0.020, "feedback_raw": 267, "command_raw": 230},
                    {"gap_m": 0.065, "feedback_raw": 928, "command_raw": 909},
                    {"gap_m": 0.071, "feedback_raw": 1001},
                ],
                "closing": [
                    {"gap_m": 0.071, "feedback_raw": 999},
                    {"gap_m": 0.065, "feedback_raw": 903, "command_raw": 910},
                    {"gap_m": 0.020, "feedback_raw": 245, "command_raw": 219},
                    {"gap_m": 0.001, "feedback_raw": -1, "command_raw": 1},
                ],
            },
        }

    def load(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return load_gripper_calibration(self.path)

    def test_feedback_endpoints_and_policy_range_in_metres(self):
        calibration = self.load()
        calibration.require_coverage(0.002, JAW_WIDTH_SCALE_M - 0.002, require_commands=True)
        self.assertTrue(calibration.has_command_mapping)
        self.assertEqual(calibration.gap_from_feedback(1001, "opening"), 0.071)
        self.assertEqual(calibration.gap_from_feedback(-2, "opening"), 0.001)
        self.assertEqual(calibration.gap_from_feedback(245, "closing"), 0.020)
        self.assertAlmostEqual(
            calibration.gap_from_feedback(512, "closing"), 0.020 + (512 - 245) / (903 - 245) * 0.045
        )

    def test_asymmetric_command_and_feedback_axes_are_independent(self):
        calibration = self.load()
        self.assertEqual(calibration.command_for_gap(0.020, "opening"), 230)
        self.assertEqual(calibration.command_for_gap(0.020, "closing"), 219)
        self.assertNotEqual(
            calibration.gap_from_feedback(245, "opening"), calibration.gap_from_feedback(245, "closing")
        )
        self.assertNotEqual(
            calibration.gap_from_command(230, "opening"), calibration.gap_from_feedback(230, "opening")
        )
        command = calibration.command_for_gap(0.041, "closing")
        self.assertIs(type(command), int)
        self.assertAlmostEqual(calibration.gap_from_command(command, "closing"), 0.041, delta=0.00005)

    def test_rejects_nonphysical_samples_and_raw_unit_mixups(self):
        sample = self.data["samples"]["opening"][0]
        valid = copy.deepcopy(sample)
        cases = (
            ("gap_m", 71),
            ("gap_m", -0.002),
            ("gap_m", float("nan")),
            ("feedback_raw", 0.002),
            ("feedback_raw", True),
            ("command_raw", 1001),
            ("command_raw", -2),
        )
        for key, value in cases:
            with self.subTest(key=key, value=value):
                sample[key] = value
                with self.assertRaisesRegex(CalibrationError, key):
                    self.load()
                sample.update(valid)

    def test_duplicate_points_and_inconsistent_direction_are_rejected(self):
        rows = self.data["samples"]["opening"]
        rows[1]["feedback_raw"] = rows[0]["feedback_raw"]
        with self.assertRaisesRegex(CalibrationError, "严格单调"):
            self.load()
        for row, raw in zip(rows, (999, 901, 251, -1), strict=True):
            row["feedback_raw"] = raw
        with self.assertRaisesRegex(CalibrationError, "方向不一致"):
            self.load()

    def test_coverage_is_explicit_and_extrapolation_always_rejected(self):
        calibration = self.load()
        calibration.require_coverage(0.001, 0.071)
        with self.assertRaisesRegex(CalibrationError, "未达到策略要求"):
            calibration.require_coverage(0.001, 0.071, require_commands=True)
        for callback in (
            lambda: calibration.gap_from_feedback(1002, "opening"),
            lambda: calibration.command_for_gap(0.066, "closing"),
            lambda: calibration.gap_from_command(931, "opening"),
        ):
            with self.assertRaisesRegex(CalibrationError, "超出实测覆盖范围"):
                callback()
        with self.assertRaisesRegex(CalibrationError, "方向"):
            calibration.gap_from_feedback(245, "unknown")


class PPOGraspOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.limits = MotionLimits((0.0, -0.1, -0.1), (0.5, 0.1, 0.2), np.eye(4), 1, 0.005, 0.01, 5.0)
        tcp = np.array([0.3, 0.0, 0.04])
        self.sample = CartesianFeedback(2.0, tcp, np.zeros(3), 0.06, 0.0, 0.06, tcp, 1.0)
        self.transport = Mock()
        self.transport.check_ready.return_value = dict(collision_stage=4, workspace_calibrated=True)
        self.transport.capture_confirmed_start.return_value = ('paired frame', self.sample, np.eye(3))
        self.transport.servo.advance.return_value = self.sample
        self.policy = Mock(checkpoint_sha256='test')
        self.policy.config = SimpleNamespace(control_period=0.05, max_steps=1600)
        self.policy.calibration = SimpleNamespace(T_flange_tcp=np.eye(4))
        self.policy.start.return_value = dict(
            status='policy_request',
            cycle=0,
            scheduled_s=2.0,
            action=[0.25, 0.0, 0.0, -0.1],
            sim_envelope_ik_candidate_base_m=[0.3002, 0.0, 0.04],
            jaw_target_m=0.05985,
        )
        self.policy.step.return_value = dict(
            status='hold_estimated_requires_independent_confirmation', physical_success=None
        )

    def test_human_cancellation_precedes_capture_and_transmission(self):
        with self.assertRaisesRegex(MotionSafetyError, '未获人工确认'):
            execute_ppo_grasp(
                self.policy, self.transport, self.limits, lambda *_: False, reach=self.stage_fixtures()[0]
            )
        self.transport.capture_confirmed_start.assert_not_called()
        self.transport.servo.advance.assert_not_called()

    def test_ambiguous_transmission_failure_stops(self):
        self.transport.servo.advance.side_effect = TimeoutError('late receiver')
        with self.assertRaisesRegex(TimeoutError, 'late receiver'):
            execute_ppo_grasp(
                self.policy, self.transport, self.limits, lambda *_: True, reach=self.stage_fixtures()[0]
            )
        self.transport.servo.stop_and_hold.assert_called_once_with('ppo_fault', fault=True)
        self.policy.step.assert_not_called()

    def stage_fixtures(self):
        target = np.array([0.31, 0.0, 0.01])
        at_pregrasp = replace(self.sample, tcp_base_m=target, tcp_reference_base_m=target)
        self.transport.pregrasp_target = target
        self.transport.preview_reach.return_value = dict(
            pregrasp_tcp_base_m=target.tolist(), cube_center_base_m=[0.31, 0.0, -0.02]
        )
        self.transport.site = SimpleNamespace(motion=self.limits, geometry=SimpleNamespace(pregrasp_clearance_m=0.02))
        self.transport.servo.is_settled.return_value = True
        self.transport.capture_lift_start.return_value = ('new frame', at_pregrasp, np.eye(3))
        self.transport.servo.advance.return_value = at_pregrasp
        self.transport.servo.feedback.cycle = 0
        self.transport.servo.feedback.scheduled_s = 2.0
        self.policy.control_period_s = 0.1
        reach = Mock(checkpoint_sha256='separate reach', max_steps=3)
        reach.config = SimpleNamespace(initial_width=0.06)
        reach.request.return_value = dict(
            raw_action=[1.0, 1.0, 1.0],
            action=[1.0, 1.0, 1.0],
            tcp_candidate_base_m=[0.3002, 0.0, 0.04],
            jaw_target_m=0.06,
        )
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
        self.transport.capture_confirmed_start.assert_called_once_with(
            self.transport.check_ready.return_value, reach_preview=self.transport.preview_reach.return_value
        )
        reach.request.assert_called_once_with(self.sample, self.transport.pregrasp_target)
        self.assertEqual(self.transport.servo.advance.call_args_list[0].kwargs['jaw_target_m'], 0.06)
        self.assertIs(self.policy.start.call_args.args[1], at_pregrasp)
        self.assertEqual(self.policy.start.call_args.args[0], 'new frame')
        self.assertEqual(
            [call.args[0] for call in log.stage.call_args_list],
            ['awaiting_ppo_confirmation', 'ppo_reach', 'pregrasp', 'ppo_lift'],
        )
        self.assertEqual(result['ppo_reach_arrival']['error_m'], 0.0)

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
        self.assertEqual(
            [call.args for call in self.transport.servo.stop_and_hold.call_args_list],
            [('ppo_fault',), ('ppo_fault',)],
        )


class TransportRegressionTests(unittest.TestCase):
    def test_jaw_position_can_finish_with_unchanged_encoder_inside_tolerance(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        transport._jaw_sent_at = 1.0
        transport._jaw_before_command = SimpleNamespace(mode=2, opening_raw=436, timestamp_s=0.98)
        transport._last_jaw = transport._jaw_before_command
        transport._jaw_command_direction = 'closing'
        transport._jaw_command_width_m = 0.03168
        transport._record = Mock()
        stopped = SimpleNamespace(mode=2, opening_raw=436, timestamp_s=1.31)
        self.assertFalse(transport._jaw_position_complete(stopped, 0.03211409))
        transport._last_jaw = SimpleNamespace(mode=2, opening_raw=436, timestamp_s=1.2)
        self.assertTrue(transport._jaw_position_complete(stopped, 0.03211409))
        self.assertFalse(transport._jaw_position_complete(stopped, 0.0325))
        self.assertFalse(transport._jaw_position_complete(SimpleNamespace(mode=4, opening_raw=436), 0.03211409))

    def test_continuous_grip_pauses_until_force_recovers_at_the_same_opening(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        transport._force_pick_at = 1.0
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
        transport.gripper_limits = SimpleNamespace(completion_timeout_s=20.0)
        transport._arm_sent, transport._jaw_sent = False, True
        transport._jaw_sent_at, transport._force_pick_at = 1.0, None
        transport.feedback = Mock()
        transport._record = Mock()
        transport._read_jaw = Mock(
            side_effect=[
                SimpleNamespace(mode=2, opening_raw=436, timestamp_s=1.26),
                SimpleNamespace(mode=2, opening_raw=435, timestamp_s=1.31),
                SimpleNamespace(mode=2, opening_raw=436, timestamp_s=1.38),
            ]
        )
        with (
            patch('realman_rl_simtoreal.hardware.servo.monotonic', return_value=1.25),
            patch('realman_rl_simtoreal.hardware.servo.sleep'),
        ):
            transport.stop_and_hold('ppo_fault', fault=True)
        self.assertEqual(
            [call.args[0] for call in transport._record.call_args_list],
            ['stop_requested', 'jaw_stop_confirmed', 'stop_confirmed'],
        )

    def test_idle_opening_mode_uses_measured_gap_before_accepting_handoff(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        transport._initial_width = 0.06
        transport._initial_gap_tolerance = 0.001
        transport.gaps = load_gripper_calibration(ROOT / 'real_data/calibration/gripper_gap.onsite_ppo.json')
        reopened = SimpleNamespace(mode=1, opening_raw=837)
        self.assertAlmostEqual(transport._initial_jaw_width(reopened), 0.06016, places=5)
        with self.assertRaisesRegex(MotionSafetyError, '60 mm'):
            transport._initial_jaw_width(SimpleNamespace(mode=5, opening_raw=837))
        with self.assertRaisesRegex(MotionSafetyError, '60 mm'):
            transport._initial_jaw_width(SimpleNamespace(mode=1, opening_raw=900))

    def test_submillimetre_readback_tolerance_only_applies_to_the_measured_floor(self):
        limits = MotionLimits((0.0, -0.1, -0.02755), (0.5, 0.1, 0.2), np.eye(4), 1, 0.005, 0.01, 5.0)
        actual = np.array([0.322243125, -0.021588664, -0.027551696])
        target = np.array([0.322450777, -0.021600275, -0.02740])
        sample = CartesianFeedback(1.0, actual, np.zeros(3), 0.035, 0.0, 0.035, target, 1.0)
        guard_cartesian_feedback(sample, limits, check_speed=False)
        with self.assertRaisesRegex(MotionSafetyError, '已接受 TCP 参考'):
            guard_cartesian_feedback(replace(sample, tcp_reference_base_m=actual), limits, check_speed=False)
        with self.assertRaisesRegex(MotionSafetyError, '实测 TCP'):
            guard_cartesian_feedback(
                replace(sample, tcp_base_m=actual - [0.0, 0.0, 0.0002]), limits, check_speed=False
            )

    def test_settled_segment_accepts_small_tracking_error_after_stationary_readback(self):
        transport = RealManCartesianServo.__new__(RealManCartesianServo)
        limits = MotionLimits((0.0, -0.1, -0.02755), (0.5, 0.1, 0.2), np.eye(4), 1, 0.005, 0.01, 5.0)
        transport.limits = limits
        transport._record = Mock()
        actual = np.array([0.322243125, -0.021588664, -0.027551696])
        target = np.array([0.322450777, -0.021600275, -0.02740])
        transport._pending = (actual + [0.0, 0.0, 0.0001], target, np.zeros(6), 0.0)
        transport._last_trajectory = 0
        last_flange = np.eye(4)
        last_flange[:3, 3] = actual
        transport._last_arm = SimpleNamespace(T_base_flange=last_flange)
        with patch('realman_rl_simtoreal.hardware.servo.monotonic', return_value=0.20):
            transport._check_pending_arm(actual, 0)
            self.assertIsNotNone(transport._pending)
        with patch('realman_rl_simtoreal.hardware.servo.monotonic', return_value=0.35):
            transport._check_pending_arm(actual, 0)
            self.assertIsNotNone(transport._pending)  # About 0.257 mm from the target.
            closer = actual + [0.00002, 0.0, 0.0]
            transport._check_pending_arm(closer, 0)
        self.assertIsNone(transport._pending)

    def test_confirmation_keeps_the_displayed_reach_goal_and_rejects_target_changes(self):
        transport = GraspSession.__new__(GraspSession)
        transport.arm = Mock()
        transport.servo = Mock()
        transport.site = SimpleNamespace(geometry=SimpleNamespace(max_target_shift_m=0.003))
        transport.pregrasp_target = None
        preview = dict(cube_center_base_m=[0.329, -0.022, -0.030], pregrasp_tcp_base_m=[0.329, -0.022, -0.00605])
        transport._capture_start = Mock()
        with patch('realman_rl_simtoreal.deployment.require_grip_plus'):
            transport._capture_start.return_value = (
                None,
                None,
                dict(final_cube_center_base_m=[0.329, -0.026, -0.030]),
            )
            with self.assertRaisesRegex(MotionSafetyError, '确认期间方块中心偏移'):
                transport.capture_confirmed_start({'collision_stage': 4}, reach_preview=preview)
            transport.servo.hold_jaw_above.assert_not_called()
            transport._capture_start.return_value = (
                None,
                None,
                dict(final_cube_center_base_m=[0.329, -0.0225, -0.030]),
            )
            transport.capture_confirmed_start({'collision_stage': 4}, reach_preview=preview)
        np.testing.assert_array_equal(transport.pregrasp_target, preview['pregrasp_tcp_base_m'])
        transport.servo.hold_jaw_above.assert_called_once_with(preview['pregrasp_tcp_base_m'][2])

    def test_feedback_timeout_discards_old_reply_and_waits_for_fresh_slot(self):
        record = Mock()
        feedback = FeedbackCycle(Mock(), 100, period_s=0.1, tolerance_s=0.02, max_skipped_cycles=1, record=record)
        feedback.start(0.0)
        jaw = Mock(side_effect=(HardwareTimeout('read timeout'), 'late', 'current'))
        t = [0.0]

        def wait(seconds):
            t[0] += seconds

        def read_sample(*, ik_fraction, release_s, cycle):
            if release_s == 0.1:
                feedback.read('jaw', jaw)
            self.assertEqual(jaw.call_count, 3)
            self.assertEqual(ik_fraction, 0.0)
            self.assertEqual(cycle, 2)
            return ('fresh', None)

        with (
            patch('realman_rl_simtoreal.hardware.servo.monotonic', side_effect=lambda: t[0]),
            patch('realman_rl_simtoreal.hardware.servo.sleep', side_effect=wait),
        ):
            self.assertEqual(feedback.read_next(read_sample, 0.02, 1.0), 'fresh')
        self.assertEqual(feedback.cycle, 2)
        self.assertEqual(feedback.skipped_cycles, 1)
        self.assertEqual(
            [call.args[0] for call in record.call_args_list], ['feedback_missed', 'feedback_resynchronized']
        )

    def test_speed_window_tolerates_poll_jitter_but_blocks_sustained_overspeed(self):
        speed = MotionSpeedMonitor(0.005, 10.0)

        def sample(t, x):
            state = SimpleNamespace(
                request_start_s=t, request_end_s=t + 0.003, timestamp_s=t + 0.0015, joint_deg=np.zeros(6)
            )
            speed.observe(state, np.array([x, 0.0, 0.0]))

        sample(0.0, 0.0)
        sample(0.02, 0.0002)  # A 10 mm/s two-sample estimate within the position/time uncertainty.
        sample(0.13, 0.00055)
        with self.assertRaisesRegex(MotionSafetyError, '线速度'):
            sample(0.26, 0.0018)

    def test_joint_planner_routes_around_collision_from_a_nonzero_start(self):
        start, goal = np.array([-0.7, 0.0]), np.array([0.7, 0.0])
        bounds = np.ones(2)

        def edge_is_safe(a, b):
            samples = joint_edge_samples(a, b, 0.02)
            return np.all(np.linalg.norm(samples, axis=1) >= 0.25)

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
        transport._width_m = 0.022
        transport._force_grip_gate = None
        transport.gripper_limits = SimpleNamespace(empty_closed_feedback_raw=-2, completion_timeout_s=5)
        transport.gripper = Mock()
        transport.gripper.has_grip.return_value = False
        grasp_tcp = np.array([0.32, 0.0, -0.026])
        self.assertFalse(transport._requires_force_pick(grasp_tcp, 0.019))
        transport.enable_grasp(ForceGripWindow(np.array([0.32, 0.0]), 0.02, -0.026, 0.003))
        self.assertFalse(transport._requires_force_pick(np.array([0.32, 0.0, -0.006]), 0.019))
        self.assertFalse(transport._requires_force_pick(grasp_tcp, 0.03))
        self.assertTrue(transport._requires_force_pick(grasp_tcp, 0.019))
        transport.hold_jaw_above(-0.006)
        self.assertFalse(transport._requires_force_pick(grasp_tcp, 0.019))
        transport.enable_grasp(ForceGripWindow(np.array([0.32, 0.0]), 0.02, -0.026, 0.003))
        transport._force_pick_at = 1.0
        empty = SimpleNamespace(mode=2, opening_raw=-2, timestamp_s=1.2)
        with self.assertRaisesRegex(MotionSafetyError, '方块未夹住'):
            transport._check_grip_feedback(empty)
        transport.gripper.has_grip.return_value = True
        held = SimpleNamespace(mode=6, opening_raw=250, force_g=150, timestamp_s=1.5)
        transport._check_grip_feedback(held)
        self.assertTrue(transport._grip_verified)
        self.assertIsNone(transport._force_pick_at)
        self.assertFalse(transport._requires_force_pick(grasp_tcp, 0.019))


class InsertionHardwareTests(unittest.TestCase):
    """全程使用运动学替身与虚拟时间，不初始化硬件 SDK。"""

    def setUp(self):
        from realman_rl_simtoreal.control import ArmState
        from realman_rl_simtoreal.hardware.safety import InsertionGuard
        from realman_rl_simtoreal.insertion import DOWN, InsertionGeometry, matrices
        from realman_rl_simtoreal.preflight import InsertionSite

        self.site = site = InsertionSite()
        # 原 40 mm 夹具的透传替身，保持独立于现场装夹和通信周期。
        site.motion = replace(site.motion, workspace_min_m=(.25, -.1, -.03), workspace_max_m=(.45, .1, .24),
                              max_step_m=.0005)
        site.servo['contact_speed_m_s'] = .002
        site.servo['contact_cruise_m_s'] = .0016
        site.geometry = InsertionGeometry(center=(0., 0.), table=0., edge=.04, height=.04,
                                           peg=(.02, .04, .07), tip_tcp=(0., 0., .044))
        site.period = .05
        site.force.update(max_force_n=2., max_torque_nm=0.5, contact_sign=-1, lateral_n=.045)
        site.grip.update(held_feedback_raw=[530, 560], held_force_g=[100, 400])
        self.clock = 1.
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)

        def advance(dt):
            self.clock += dt

        for path in ('deployment', 'hardware.arm', 'hardware.gripper', 'hardware.servo'):
            self.patches.enter_context(patch('realman_rl_simtoreal.' + path + '.monotonic', lambda: self.clock))
        self.patches.enter_context(patch('realman_rl_simtoreal.hardware.servo.sleep', advance))
        self.jaw = GripperState(True, True, 548, 200, 25, 6, 0, 0.)
        self.client = Mock()
        self.client.rm_get_arm_current_trajectory.return_value = {'return_code': 0, 'trajectory_type': 0}
        self.client.rm_get_current_work_frame.return_value = (0, dict(name='Base', pose=[0.]*6))
        self.client.rm_get_current_tool_frame.return_value = (0, dict(name='Grip_plus', pose=[0,0,.256,0,0,0]))
        self.client.rm_get_collision_stage.return_value = (0, 4)
        self.client.rm_get_gripper_state.return_value = (0, dict(status=1, enable_state=1, actpos=548,
                                                                current_force=200, temperature=25, mode=6, error=0))
        self.client.rm_set_arm_stop.return_value = 0
        self.w = np.zeros(6)
        channels = ('force_data', 'zero_force_data', 'tool_zero_force_data', 'work_zero_force_data')
        def measured():
            values = self.w.copy()
            values[0] += .001 * np.sin(self.clock * 80)
            return 0, dict.fromkeys(channels, values)

        self.client.rm_get_force_data.side_effect = measured
        self.arm = RealManArm('192.0.2.1', enable_motion=True, limits=site.motion, pose_stream=True,
                              confirm=lambda *_: True)
        self.arm._connection._client = self.client
        self.arm._connection.connected = True
        self.snapshot = snap = SimpleNamespace(joint_low=np.array(REALMAN_HARDWARE.joint_min_deg),
                                              joint_high=np.array(REALMAN_HARDWARE.joint_max_deg),
                                              controller_tool=site.motion.T_flange_tcp, collision_stage=4)
        self.guard = InsertionGuard(site, snap, .04)
        kin = self.guard.kin
        self.q = kin.solve_ik(np.array([.34, .01, .085]), np.deg2rad([0,6,89,0,85,-180]), np.array(DOWN)).q

        def state():
            p, r = kin.fk(self.q)
            flange = np.eye(4)
            flange[:3, :3], flange[:3, 3] = r, p - r[:, 2] * .256
            rpy = [np.arctan2(r[2, 1], r[2, 2]), -np.arcsin(r[2, 0]), np.arctan2(r[1, 0], r[0, 0])]
            return ArmState(np.rad2deg(self.q), np.r_[p, rpy], flange, (0,), self.clock, self.clock)

        self.arm.read_state = state
        self.arm.motion_snapshot = lambda: snap
        snap.state = state()
        snap.tcp, snap.rotation = kin.fk(self.q)

        def follow(pose, high, mode, radio):
            self.assertEqual((high, mode, radio), (False, 0, 0))
            r = matrices(np.array(pose[3:]))
            self.q = kin.solve_ik(pose[:3], self.q, r, position_tolerance=2e-6, damping=.002).q
            return 0

        self.client.rm_movep_canfd.side_effect = follow

    def delay_gripper(self, *delays):
        remaining = iter(delays)

        def read():
            self.clock += next(remaining, 0.)
            return self.client.rm_get_gripper_state.return_value

        self.client.rm_get_gripper_state.side_effect = read

    def test_insertion_startup_requires_force_report_and_interactive_terminal(self):
        from io import StringIO
        from realman_rl_simtoreal.deployment import confirm_motion
        from realman_rl_simtoreal.preflight import InsertionSite
        from scripts.deploy import main
        from tools.test_insertion_force import analyze

        noise = np.zeros((100, 6))
        noise[::2, 0] = .002
        with TemporaryDirectory() as directory, \
             patch('realman_rl_simtoreal.deployment.RealManArm', side_effect=OSError('模拟连接中断')) as arm, \
             patch('sys.stdin.isatty', return_value=True) as tty, patch('builtins.print') as output:
            report = Path(directory) / 'force.json'
            report.write_text(json.dumps(analyze(InsertionSite(), noise, [noise] * 6)))
            args = ['insertion', '--ip', '192.0.2.1', '--run-dir', directory]
            self.assertEqual(main([*args, '--execute']), 1)
            self.assertEqual(json.loads(output.call_args_list[0].args[0])['missing_for_motion'], ['--force-report'])
            args.extend(['--force-report', str(report)])
            self.assertEqual(main([*args, '--validate-site']), 0)
            self.assertEqual(json.loads(output.call_args.args[0])['missing_for_motion'], [])
            tty.return_value = False
            with patch('sys.stderr', new_callable=StringIO) as stderr, self.assertRaises(SystemExit):
                main([*args, '--execute'])
            self.assertIn('现场交互终端', stderr.getvalue())
            arm.assert_not_called()
            tty.return_value = True
            self.assertEqual(main([*args, '--execute']), 1)
            arm.assert_called_once()
            self.assertIs(arm.call_args.kwargs['enable_motion'], True)
            self.assertIs(arm.call_args.kwargs['confirm'], confirm_motion)
            self.assertIn('模拟连接中断', str(output.call_args))

    def test_insertion_rejected_by_operator_sends_no_motion(self):
        from tools.test_insertion_force import analyze

        noise = np.zeros((100, 6))
        noise[::2, 0] = .002
        self.arm._confirm = Mock(return_value=False)
        with self.assertRaisesRegex(MotionSafetyError, '未获人工确认 · insert_held'):
            self.check_insertion(analyze(self.site, noise, [noise] * 6), gap=.025, yaw=15.)
        self.arm._confirm.assert_called_once()
        self.client.rm_movep_canfd.assert_not_called()
        self.client.rm_set_arm_stop.assert_not_called()

    def test_approach_and_contact_turn_limits(self):
        site = self.site
        self.assertEqual(site.servo['approach_angular_speed_deg_s'], 9.)
        self.assertAlmostEqual(np.rad2deg(site.angular_speed), 3.)
        for stop, turn in ((False, False), (False, True), (True, False), (True, True)):
            site.servo.update(low_follow_stop_verified=stop, approach_turn_verified=turn)
            self.assertAlmostEqual(np.rad2deg(site.turn_rate(approach=True)), 3. if stop and turn else 1.5)
            self.assertAlmostEqual(np.rad2deg(site.turn_rate()), 1.5)

    def test_approach_turn_ramps_up_and_down_without_overshoot(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        self.guard.frame = Mock()
        self.site.period = .1
        stream = PoseStream(self.arm, self.guard, self.jaw, Mock())
        left = 2.
        steps = []
        for _ in range(50):
            stream._smooth_step(np.zeros(3), np.deg2rad([0., 0., left]), .001, approach_turn=True)
            step = np.rad2deg(stream.step[5])
            self.assertTrue(0. < step <= min(.15, left) + 1e-12)
            steps.append(step)
            left -= step
            if left < 1e-10:
                break
        np.testing.assert_allclose(steps[:5], [.03, .06, .09, .12, .15])
        self.assertTrue(np.all(np.diff(steps[-5:]) <= 1e-12))
        self.assertAlmostEqual(sum(steps), 2.)
        # 两项验收都通过的虚拟工位也不得按 4.5°/s 发送，更不能带入接触阶段。
        self.site.servo.update(low_follow_stop_verified=True, approach_turn_verified=True)
        for contact, limit in ((False, .30), (True, .15)):
            stream.contact = contact
            stream.step.fill(0.)
            for _ in range(6):
                stream._smooth_step(np.zeros(3), np.deg2rad([0., 0., 2.]), .001, approach_turn=True)
            self.assertAlmostEqual(np.rad2deg(stream.step[5]), limit)

    def test_axial_relief_does_not_replace_smoothed_lateral_and_rotation(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        stream = PoseStream(self.arm, self.guard, self.jaw, Mock())
        stream.contact = True
        turn = self.site.turn_rate() * stream.period
        stream.step[:] = [.0002, 0., -.0001, 0., turn, 0.]
        stream._smooth_step(np.array([-.0002, 0., .0001]), np.array([0., -turn, 0.]),
                            .0004, approach_turn=False)
        self.assertAlmostEqual(stream.step[2], .0001)
        self.assertGreater(stream.step[0], 0.)
        self.assertAlmostEqual(stream.step[4], turn / 2)
        stream._smooth_step(np.array([0., 0., .0004]), np.zeros(3), .0004, approach_turn=False)
        self.assertLessEqual(np.linalg.norm(stream.step[:3]), .0004)

    def test_insertion_workspace_uses_pose_and_joint_limits(self):
        from realman_rl_simtoreal.hardware.safety import InsertionGuard
        from realman_rl_simtoreal.insertion import DOWN
        from realman_rl_simtoreal.preflight import InsertionSite

        guard = InsertionGuard(InsertionSite(), self.snapshot, .0434)
        # 换位后的实测观察位，X、Y 均在旧矩形以外。
        q = np.deg2rad([-17.63, -16.822, 87.993, -1.568, 111.275, -187.326])
        point, tool = guard.check(q)
        np.testing.assert_allclose(point, [.180945, -.067892, .213325], atol=.001)
        guard.solve(q, (point, tool))
        with self.assertRaisesRegex(MotionSafetyError, '腕心'):
            guard.solve(q, (np.array([.90, .1, .04]), np.array(DOWN)))
        self.snapshot.joint_low[0] = -15.
        with self.assertRaisesRegex(MotionSafetyError, '关节限位'):
            guard.check(q)

    def test_insertion_accepts_different_grips_but_checks_loss_from_start(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream
        from realman_rl_simtoreal.preflight import InsertionSite

        site = InsertionSite()
        jaw = replace(self.jaw, opening_raw=597, force_g=1773)
        stream = PoseStream(self.arm, SimpleNamespace(site=site, snapshot=self.snapshot), jaw, Mock())
        self.assertAlmostEqual(site.jaw_width(jaw), .0434, delta=.0001)
        stream._jaw_width(replace(jaw, opening_raw=600, force_g=1710))
        for change in (dict(mode=5), dict(opening_raw=605), dict(force_g=1660), dict(force_g=2151)):
            with self.subTest(change=change), self.assertRaises(MotionSafetyError):
                stream._jaw_width(replace(jaw, **change))

    def test_insertion_reports_missing_side_before_motion(self):
        from realman_rl_simtoreal.preflight import observe_insertion

        with patch('realman_rl_simtoreal.preflight.require_policy_camera'), \
             patch('realman_rl_simtoreal.preflight.RealCubeLocalizer.wrist_frame',
                   return_value=(Mock(), self.snapshot.state)), \
             patch('realman_rl_simtoreal.preflight.locate_sides', return_value=(None, Mock())), \
             self.assertRaisesRegex(MotionSafetyError, '黄色 0/12，深蓝 12/12'):
            observe_insertion(self.site, Mock(), self.arm, self.snapshot)
        self.client.rm_movep_canfd.assert_not_called()

    def test_insertion_noisy_preflight_aborts_before_confirmation_or_commands(self):
        from tools.test_insertion_force import analyze

        noise = np.zeros((100, 6))
        noise[::2, 0] = .002
        report = analyze(self.site, noise, [noise] * 6)
        measure = self.client.rm_get_force_data.side_effect

        def noisy():
            self.w[2] = .5 if self.w[2] <= 0 else -.5
            return measure()

        self.client.rm_get_force_data.side_effect = noisy
        self.arm._confirm = Mock()
        with self.assertRaisesRegex(MotionSafetyError, '静止轴向力噪声'):
            self.check_insertion(report, gap=.025, yaw=15.)
        self.arm._confirm.assert_not_called()
        self.client.rm_movep_canfd.assert_not_called()
        self.client.rm_set_arm_stop.assert_not_called()

    def test_pose_stream_failure_locks_without_retry(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        with self.assertRaises(HardwareError):
            with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
                stream.confirm('test', {})
                stream.baseline()
                self.client.rm_movep_canfd.side_effect = lambda *_: -1
                stream.send(np.zeros(3), np.zeros(3))
        self.client.rm_movep_canfd.assert_called_once()
        self.client.rm_set_arm_stop.assert_called_once()
        with self.assertRaises(MotionSafetyError):
            self.arm.require_motion_enabled()

    def test_measured_side_height_and_tcp_offset(self):
        from realman_rl_simtoreal.deployment import estimated_insertion
        from realman_rl_simtoreal.hardware.safety import InsertionGuard
        from realman_rl_simtoreal.insertion import ContactSettings, DOWN, Sensors
        from realman_rl_simtoreal.preflight import InsertionSite

        site = InsertionSite()
        g = site.geometry
        guard = InsertionGuard(site, self.snapshot, .044)
        np.testing.assert_allclose(guard.model.geom('left_box').size, [.022, .022, .0205])
        np.testing.assert_allclose(guard.model.geom('target_box').size, [.01025, .022, .0375])
        centers = np.array([[-.035, 0, .0205], [.035, 0, .0205]])
        for bottom, passed in [(.041, False), (.0025, False), (.001, True)]:
            tcp = np.array([0., 0., bottom + g.tip_tcp[2]])
            s = Sensors(tcp, np.array(DOWN), tcp, .044, np.zeros(6), centers, np.stack([np.eye(3)] * 2), g)
            self.assertAlmostEqual(s.guide_height, bottom - .001)
            depth, stable = estimated_insertion(s, True, ContactSettings())
            self.assertAlmostEqual(depth, .041 - bottom)
            self.assertEqual(stable, passed)
        self.assertAlmostEqual(s.gap, .026)
        self.assertAlmostEqual(s.guide_gap, .0255)

    def test_side_area_is_advisory_but_travel_is_limited(self):
        from realman_rl_simtoreal.deployment import check_side_limits, estimated_insertion
        from realman_rl_simtoreal.insertion import ContactGuide, ContactSettings, DOWN, Sensors
        from realman_rl_simtoreal.preflight import InsertionSite

        site = InsertionSite()
        g = site.geometry
        initial = np.array([[-.035, 0., .0205], [.035, 0., .0205]])
        centers = initial.copy()
        centers[1, 0] += .009
        p = np.array([0., 0., g.tip_tcp[2] + .001])
        s = Sensors(p, np.array(DOWN), p, .044, np.zeros(6), centers, np.stack([np.eye(3)] * 2), g)
        guide = ContactGuide.start(s)
        self.assertLess(check_side_limits(s, initial, site.servo, guide), 0.)
        self.assertTrue(estimated_insertion(s, True, ContactSettings())[1])
        guide.direction, guide.push = 1, True
        s = replace(s, tcp=p + [.013, 0., .039])
        log = Mock()
        with self.assertRaisesRegex(MotionSafetyError, '推拨行程'):
            check_side_limits(s, initial, site.servo, guide, log=log, timestamp=4.)
        trip = log.record.call_args
        self.assertEqual(trip.args, ('side_limit_trip',))
        self.assertAlmostEqual(trip.kwargs['estimated_travel_m'][1], .009)
        self.assertGreater(trip.kwargs['possible_travel_m'][1], .010)
        self.assertEqual(trip.kwargs['state_timestamp_s'], 4.)

    def test_bottom_requires_full_depth_alignment_and_mild_load(self):
        from realman_rl_simtoreal.control import rotation_matrix
        from realman_rl_simtoreal.deployment import estimated_insertion
        from realman_rl_simtoreal.insertion import ContactSettings, DOWN, Sensors
        from realman_rl_simtoreal.preflight import InsertionSite

        site = InsertionSite()
        g = site.geometry
        settings = ContactSettings(magnitude_only=True, lateral_n=.3)
        centers = np.array([[-.035, 0., .0205], [.035, 0., .0205]])

        def check(*, dz=0., tilt=0., y=0., axial=-1.2, lateral=.1, still=True):
            tool = rotation_matrix([tilt, 0., 0.]) @ DOWN
            p = np.array([0., y, -.009073 - site.table + dz])
            wrench = np.array([lateral, 0., axial, 0., 0., 0.])
            s = Sensors(p, tool, p, .044, wrench, centers, np.stack([np.eye(3)] * 2), g)
            return estimated_insertion(s, still, settings)

        depth, passed = check()
        self.assertTrue(passed)
        self.assertAlmostEqual(depth, .041)
        self.assertTrue(check(axial=1.2)[1])
        for change in (dict(still=False), dict(dz=-.0001), dict(dz=.003), dict(tilt=.04),
                       dict(y=.014), dict(lateral=.5), dict(axial=-1.9), dict(dz=.041)):
            self.assertFalse(check(**change)[1], change)

    def test_contact_readback_never_authorizes_a_command_into_the_table_margin(self):
        from realman_rl_simtoreal.hardware.safety import InsertionGuard
        from realman_rl_simtoreal.insertion import DOWN, TaskFrame
        from realman_rl_simtoreal.preflight import InsertionSite

        self.site.geometry = InsertionSite().geometry
        transform = np.eye(4)
        transform[:3, 3] = [.34, .01, self.site.table]
        guard = InsertionGuard(self.site, self.snapshot, .044, frame=TaskFrame(transform))
        for dz in (.0004, -.0001):
            p = np.array([.34, .01, -.009073 + dz])
            ik = guard.kin.solve_ik(p, self.q, np.array(DOWN), position_tolerance=1e-7, seed_weight=1e-7)
            self.assertTrue(ik.success)
            with self.assertRaisesRegex(MotionSafetyError, '桌面保护'):
                guard.check(ik.q, contact=True)
            if dz > 0:
                guard.check(ik.q, contact=True, feedback=True)
            else:
                with self.assertRaisesRegex(MotionSafetyError, '桌面保护'):
                    guard.check(ik.q, contact=True, feedback=True)

    def test_bottom_stops_stream_then_checks_contact_without_resending(self):
        from realman_rl_simtoreal.preflight import InsertionSite
        from tools.test_insertion_force import analyze

        site = InsertionSite()
        self.site = site
        self.arm._limits = site.motion
        self.jaw = replace(self.jaw, opening_raw=597, force_g=1773)
        self.client.rm_get_gripper_state.return_value[1].update(actpos=597, current_force=1773)

        def confirm(action, details):
            self.assertEqual(action, 'insert_held')
            self.assertIn('axial_p99_n', details)
            self.assertTrue(details['path'])
            self.client.rm_movep_canfd.assert_not_called()
            self.clock += 30.  # 人工等待不计入透传反馈周期
            return True

        self.arm._confirm = confirm
        noise = np.zeros((100, 6))
        noise[::2, 0] = .002
        report = analyze(site, noise, [noise] * 6)
        follow = self.client.rm_movep_canfd.side_effect

        def touch(pose, *args):
            self.assertFalse(self.client.rm_set_arm_stop.called)
            self.assertGreaterEqual(pose[2], -.009073 + .00075)
            if pose[2] <= -.009073 + .0011:
                # 模拟实际位姿超前 0.35 mm。允许回读到达近桌区，禁止向该区发令。
                pose = np.array(pose)
                pose[2] -= .00035
                self.w[2] = -1.2
                self.delay_gripper(.106616)  # 即使触底帧迟到也要立即止停
            return follow(pose, *args)

        self.client.rm_movep_canfd.side_effect = touch
        rows = self.check_insertion(report, gap=.025, yaw=15., completion='bottom_contact', outside='y')
        self.client.rm_set_arm_stop.assert_called_once()
        self.assertLess(rows[-1]['clearance_mm'], .75)
        self.assertTrue(rows[-1]['bottom_contact'])
        self.assertGreaterEqual(rows[-1]['hold_s'], .5)

    def test_free_approach_only_allows_lag_along_the_segment(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        stream = PoseStream(self.arm, self.guard, self.jaw, Mock())
        p, r = self.snapshot.tcp, self.snapshot.rotation
        stream.travel_axis = np.array([0., 0., -1.])
        stream.check_lag(p, r, p + [.0006, 0., -.007], r)
        for delta in ([.0011, 0., -.007], [0., 0., .0011], [0., 0., -.0081]):
            with self.assertRaises(MotionSafetyError):
                stream.check_lag(p, r, p + delta, r)
        stream.travel_axis = None
        stream.contact = True
        stream.check_lag(p, r, p + [0., 0., -.00103], r)
        stream.check_lag(p, r, p + [0., 0., -.00149], r)
        with self.assertRaises(MotionSafetyError):
            stream.check_lag(p, r, p + [0., 0., -.00151], r)
        self.assertEqual(stream.log.record.call_args.kwargs['source'], 'candidate')
        from realman_rl_simtoreal.control import rotation_matrix
        with self.assertRaisesRegex(MotionSafetyError, '角误差'):
            stream.check_lag(p, r, p, rotation_matrix([0., .018, 0.]) @ r)

    def test_contact_lead_budget_and_feedback_trip(self):
        from realman_rl_simtoreal.deployment import RunLog
        from realman_rl_simtoreal.insertion import ContactGuide, Sensors

        with self.assertRaisesRegex(MotionSafetyError, '1.60/1.5'), self.insertion_stream() as stream:
            stream.contact = True
            stream.log = log = RunLog(self.patches.enter_context(TemporaryDirectory()))
            log.stage('insertion')
            self.client.rm_movep_canfd.side_effect = lambda *_: 0
            for _ in range(17):
                sample = stream.read()
                stream.send(np.array([.0005, 0., 0.]), np.zeros(3))
            self.assertAlmostEqual(np.linalg.norm(stream.reference - sample.tcp), .00095)
            tcp, tool = stream.guard.frame.to_task(sample.tcp, sample.rotation)
            est = stream.guard.estimate
            guide = ContactGuide.start(Sensors(tcp, tool, tcp, sample.width, np.zeros(6),
                                               est.centers, est.rotations, self.site.geometry))
            stream.reference = sample.tcp + [.0016, 0., 0.]
            stream.read(guide=guide)
        trip = next(r for r in log._events if r['event'] == 'lag_trip')
        self.assertEqual(trip['source'], 'feedback')
        self.assertAlmostEqual(trip['path_error_m'], .0016)
        np.testing.assert_allclose(trip['delta_task_m'], [.0016, 0., 0.], atol=1e-10)
        for key in ('joint_deg', 'reference_m', 'jaw', 'channels', 'corrected_tool', 'filtered_tool', 'dt_s',
                    'gap_m', 'depth_mm', 'margin_m', 'stalled', 'pair_latency_s'):
            self.assertIn(key, trip)
        self.assertEqual(log._events[-1]['event'], 'stop_confirmed')
        log.record('lag_trip', source='candidate', lag_m=.002, angular_lag_deg=1.2)
        log.finish('failed')
        self.assertAlmostEqual(log.summary['max_lag_m'], .0016)

    def test_slow_but_advancing_approach_gets_its_own_settle_time(self):
        from collections import deque
        from realman_rl_simtoreal.hardware.servo import PoseStream

        self.site.period = .1
        self.site.motion = replace(self.site.motion, max_step_m=.0012, completion_timeout_s=1.)
        self.guard.frame = Mock()
        follow = self.client.rm_movep_canfd.side_effect
        queue = deque()
        def delayed(*args):
            queue.append(args)
            return follow(*queue.popleft()) if len(queue) >= 9 else 0
        self.client.rm_movep_canfd.side_effect = delayed
        goal = self.snapshot.tcp - [0., 0., .045]
        with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
            stream.confirm('test', {})
            stream.baseline()
            start = self.clock
            stream.move((goal, self.snapshot.rotation))
            self.assertGreater(self.clock - start, 1.2 * .045 / .012 + 1.)
            self.assertLess(self.clock - start, 10.)
            self.assertIsNone(stream.travel_axis)
            np.testing.assert_allclose(stream.last.tcp, goal, atol=.0001)
        self.client.rm_set_arm_stop.assert_not_called()

    def check_stalled_approach(self, distance, message):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        self.guard.frame = Mock()
        self.client.rm_movep_canfd.side_effect = lambda *_: 0
        with self.assertRaisesRegex(HardwareTimeout, message):
            with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
                stream.confirm('test', {})
                stream.baseline()
                stream.move((self.snapshot.tcp - [0., 0., distance], self.snapshot.rotation))
        self.client.rm_set_arm_stop.assert_called_once()
        with self.assertRaises(MotionSafetyError):
            self.arm.require_motion_enabled()

    def test_approach_stalled_in_transit(self):
        self.check_stalled_approach(.02, '行程 5 秒无进展')

    def test_approach_target_sent_but_not_reached(self):
        self.check_stalled_approach(.003, '参考已到终点')

    def insertion_stream(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream
        from realman_rl_simtoreal.preflight import fuse_sides

        center = np.r_[self.snapshot.tcp[:2], self.site.table + .020]
        pair = [(center + [sign * .033, 0., 0.], 0., 1.) for sign in (-1, 1)]
        frame, estimate, start, _ = fuse_sides(self.site, [pair] * 12)
        self.guard.frame, self.guard.estimate = frame, estimate
        self.snapshot.tcp, self.snapshot.rotation = frame.to_base(start, self.snapshot.rotation)
        self.q = self.guard.kin.solve_ik(self.snapshot.tcp, self.q, self.snapshot.rotation).q
        self.snapshot.state = self.arm.read_state()
        stream = PoseStream(self.arm, self.guard, self.jaw, Mock())
        stream.confirm('insert_held', {})
        stream.baseline()
        stream.baseline(entry=True)
        stream.send(np.zeros(3), np.zeros(3))
        self.patches.enter_context(patch('realman_rl_simtoreal.deployment.sys.stdin', isatty=lambda: True))
        self.patches.enter_context(patch('termios.tcflush'))
        self.poll = self.patches.enter_context(patch('realman_rl_simtoreal.deployment.select.select',
                                                    return_value=([1], [], [])))
        return stream

    def test_push_to_return_waits_for_stillness_and_tracking_but_allows_relief(self):
        from realman_rl_simtoreal.control import rotation_matrix
        from realman_rl_simtoreal.deployment import insert_held
        from realman_rl_simtoreal.insertion import ContactGuide, ContactSettings

        with self.insertion_stream() as stream:
            read, send = stream.read, stream.send
            commands = []

            def feedback(**kwargs):
                sample = read(**kwargs)
                if len(commands) == 3:
                    return replace(sample, still=True, tcp=sample.tcp + [.0005, 0., 0.])
                if len(commands) == 4:
                    return replace(sample, still=True, rotation=rotation_matrix([0., 0., .003]) @ sample.rotation)
                return replace(sample, still=len(commands) >= 5)

            def update(guide, s, margins):
                guide.push = not commands
                guide.opened = not guide.push
                dz = .00005 if len(commands) == 2 else -.00005
                return np.array([.00003 if guide.push else -.00003, 0., dz, 0., .0005, 0.])

            def record(dp, dr):
                send(dp, dr)
                commands.append(stream.step.copy())
                if len(commands) == 6:
                    raise StopIteration

            stream.read, stream.send = feedback, record
            with patch.object(ContactGuide, 'update', update), self.assertRaises(StopIteration):
                insert_held(stream, ContactSettings())
            np.testing.assert_allclose(commands[1], 0., atol=1e-12)
            np.testing.assert_allclose(commands[2], [0., 0., .00005, 0., 0., 0.], atol=1e-12)
            np.testing.assert_allclose(commands[3:5], 0., atol=1e-12)
            self.assertGreater(np.linalg.norm(commands[5][3:]), 0.)

    def test_stall_pauses_after_twenty_seconds_then_resumes_from_feedback(self):
        import sys
        from realman_rl_simtoreal.deployment import insert_held
        from realman_rl_simtoreal.insertion import ContactSettings

        with self.insertion_stream() as stream:
            settings = ContactSettings(period_s=.05, axial_step_m=.00008)
            self.client.rm_movep_canfd.side_effect = lambda *_: 0
            bias = stream.force.bias.copy()
            estimate = stream.guard.estimate
            started = self.clock
            counts = []

            def reply():
                self.assertFalse(stream.confirmed)
                with self.assertRaises(MotionSafetyError):
                    self.arm.require_motion_enabled()
                counts.append(self.client.rm_movep_canfd.call_count)
                if len(counts) == 1:
                    self.assertTrue(20. <= self.clock - started < 21.)
                    return 'C\n'
                return 'Q\n'

            sys.stdin.readline.side_effect = reply
            result = insert_held(stream, settings)
            self.assertEqual(result['status'], 'operator_aborted')
            self.assertIn('20 秒', result['reason'])
            self.assertGreater(counts[1], counts[0])
            self.assertEqual(self.client.rm_movep_canfd.call_count, counts[1])
            self.assertIs(estimate, stream.guard.estimate)
            np.testing.assert_array_equal(stream.force.bias, bias)
            events = [c.args[0] for c in stream.log.record.call_args_list]
            self.assertLess(events.index('stop_confirmed'), events.index('paused'))
            self.assertNotIn('pose_command', events[events.index('paused'):events.index('resumed')])
            self.assertEqual(events.count('resumed'), 1)
            commands = [c for c in stream.log.record.call_args_list if c.args[0] == 'pose_command']
            self.assertLess(np.linalg.norm(commands[counts[0]].kwargs['pose_base_wxyz'][:3] - self.snapshot.tcp),
                            .0001)

    def test_task_timeout_renews_window_and_empty_input_aborts(self):
        import sys
        from realman_rl_simtoreal.deployment import insert_held
        from realman_rl_simtoreal.insertion import ContactSettings

        self.site.motion = replace(self.site.motion, completion_timeout_s=.3)
        with self.insertion_stream() as stream:
            self.client.rm_movep_canfd.side_effect = lambda *_: 0
            sys.stdin.readline.side_effect = ['C\n', '']
            start = self.clock
            result = insert_held(stream, ContactSettings(axial_step_m=.00008))
            self.assertIn('任务', result['reason'])
            self.assertGreaterEqual(self.clock - start, .6)
            self.assertEqual(self.client.rm_set_arm_stop.call_count, 2)

    def test_unconfirmed_pause_has_no_prompt_or_motion(self):
        from realman_rl_simtoreal.deployment import pause_insertion

        with self.assertRaisesRegex(MotionSafetyError, '止停未确认'), self.insertion_stream() as stream:
            self.client.rm_get_arm_current_trajectory.return_value['trajectory_type'] = 2
            pause_insertion(stream, '等待超时')
        self.poll.assert_not_called()
        self.client.rm_movep_canfd.assert_called_once()
        with self.assertRaises(MotionSafetyError):
            self.arm.require_motion_enabled()

    def test_pending_choice_does_not_mask_overload(self):
        from realman_rl_simtoreal.deployment import pause_insertion

        with self.assertRaisesRegex(MotionSafetyError, '力矩超限'), self.insertion_stream() as stream:
            def wait(*args):
                self.w[0] = self.site.force['max_force_n'] + .01
                return [], [], []
            self.poll.side_effect = wait
            pause_insertion(stream, '等待超时')
        self.client.rm_movep_canfd.assert_called_once()
        self.assertTrue(self.arm._faulted)

    def test_resume_rechecks_tool_before_enabling_motion(self):
        import sys
        from realman_rl_simtoreal.deployment import pause_insertion

        with self.assertRaisesRegex(MotionSafetyError, '工具、负载'), self.insertion_stream() as stream:
            def change_tool():
                tool = self.client.rm_get_current_tool_frame.return_value[1]
                self.client.rm_get_current_tool_frame.return_value = (0, dict(tool, payload=1.2))
                return 'C\n'
            sys.stdin.readline.side_effect = change_tool
            pause_insertion(stream, '等待超时')
        self.client.rm_movep_canfd.assert_called_once()
        self.assertTrue(self.arm._faulted)

    def test_approach_resume_rechecks_remaining_segment(self):
        import sys
        from realman_rl_simtoreal.deployment import pause_insertion

        with self.insertion_stream() as stream:
            target = self.snapshot.tcp + [0., 0., .002], self.snapshot.rotation
            sys.stdin.readline.return_value = 'C\n'
            with patch.object(self.guard, 'preview', wraps=self.guard.preview) as preview:
                self.assertTrue(pause_insertion(stream, '接近超时', target=target))
                preview.assert_called_once()
            stream.move(target)
            np.testing.assert_allclose(stream.last.tcp, target[0], atol=.0001)

    def test_bottom_pause_only_extends_readback(self):
        import sys
        from realman_rl_simtoreal.deployment import pause_insertion

        with self.insertion_stream() as stream:
            stream.request_stop()
            sys.stdin.readline.return_value = 'C\n'
            self.assertTrue(pause_insertion(stream, '近桌验收超时'))
            stream.read()
            with self.assertRaises(MotionSafetyError):
                stream.send(np.zeros(3), np.zeros(3))
        self.client.rm_movep_canfd.assert_called_once()
        self.client.rm_set_arm_stop.assert_called_once()

    def test_translation_reserves_speed_for_controller_catchup(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        self.site.period = .1
        self.site.motion = replace(self.site.motion, max_step_m=.0012)
        self.guard.frame = Mock()
        follow = self.client.rm_movep_canfd.side_effect
        previous = self.snapshot.tcp.copy()
        steps = []

        def catch_up(pose, high, mode, radio):
            nonlocal previous
            point = np.array(pose[:3])
            delta = point - previous
            steps.append(np.linalg.norm(delta))
            previous = point
            # 两帧追赶共多走 0.2 mm，随后回到参考。
            if len(steps) in (9, 10):
                point += (len(steps) - 8) * .1 * delta
            return follow(np.r_[point, pose[3:]], high, mode, radio)

        self.client.rm_movep_canfd.side_effect = catch_up
        with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
            stream.confirm('test', {})
            stream.baseline()
            stream.move((self.snapshot.tcp - [0., 0., .04], self.snapshot.rotation))
        self.assertAlmostEqual(max(steps), .001)
        self.assertLess(steps[10], .001)
        self.client.rm_set_arm_stop.assert_not_called()

    def test_speed_trip_records_offending_frame_and_stop_evidence(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        self.site.period = .1
        log = Mock()
        with self.assertRaisesRegex(MotionSafetyError, '12.54/12'):
            with PoseStream(self.arm, self.guard, self.jaw, log) as stream:
                stream.confirm('test', {})
                stream.baseline()
                stream.travel_axis = np.array([0., 0., -1.])
                stream.send(np.zeros(3), np.zeros(3))
                # 0.2 秒回读窗口内移动 2.508 mm，模拟本次现场触发值。
                pose = np.r_[self.snapshot.tcp - [0., 0., .002508], stream.quat]
                self.client.rm_movep_canfd.side_effect(pose, False, 0, 0)
                stream.read()
        events = [c.args[0] for c in log.record.call_args_list]
        self.assertLess(events.index('speed_trip'), events.index('stop_ack'))
        self.assertIn('stop_check', events)
        self.assertEqual(events[-1], 'stop_confirmed')
        self.client.rm_set_arm_stop.assert_called_once()
        self.client.rm_movep_canfd.assert_called_once()

    def test_stop_ack_alone_is_never_confirmation(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        log = Mock()
        self.client.rm_get_arm_current_trajectory.return_value['trajectory_type'] = 2
        with self.assertRaisesRegex(MotionSafetyError, '止停未确认.*轨迹状态仍为 2'):
            with PoseStream(self.arm, self.guard, self.jaw, log) as stream:
                stream.confirm('test', {})
                stream.baseline()
                stream.send(np.zeros(3), np.zeros(3))
                raise HardwareTimeout('模拟故障')
        events = [c.args[0] for c in log.record.call_args_list]
        self.assertIn('stop_ack', events)
        self.assertNotIn('stop_confirmed', events)
        self.assertEqual(events[-1], 'stop_unconfirmed')
        self.client.rm_set_arm_stop.assert_called_once()
        with self.assertRaises(MotionSafetyError):
            self.arm.require_motion_enabled()

    def test_stop_preserves_overlapping_quiet_window(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        stream = PoseStream(self.arm, self.guard, self.jaw, Mock())
        start, state = self.clock, self.arm.read_state

        def drift():
            elapsed = self.clock - start
            joints = self.snapshot.state.joint_deg.copy()
            joints[2] += .020 if elapsed > .13 else .010 if elapsed > 0 else 0.
            return replace(state(), joint_deg=joints)

        self.arm.read_state = drift
        stream.verify_stop()
        # 第一帧越限，第二帧及之后始终在 0.010° 内，不能等到 0.30 秒。
        self.assertAlmostEqual(self.clock - start, .18)
        checks = [c.kwargs for c in stream.log.record.call_args_list if c.args[0] == 'stop_check']
        self.assertAlmostEqual(checks[-1]['quiet_s'], .16)
        self.assertIn(3, [row['reset_joint'] for row in checks])

    def test_stop_rejects_repeated_excursions_and_late_idle_reply(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        stream = PoseStream(self.arm, self.guard, self.jaw, Mock())
        state = self.arm.read_state
        count = 0

        def oscillate():
            nonlocal count
            count += 1
            return replace(state(), joint_deg=self.snapshot.state.joint_deg + .016 * (count % 5 == 0))

        self.arm.read_state = oscillate
        with self.assertRaisesRegex(HardwareTimeout, '连续静止'):
            stream.verify_stop()
        self.client.rm_get_arm_current_trajectory.assert_not_called()
        self.arm.read_state = state

        def late():
            self.clock += .11
            return 0

        self.arm.read_trajectory = late
        with self.assertRaises(HardwareTimeout):
            stream.verify_stop()
        self.assertNotIn('stop_confirmed', [c.args[0] for c in stream.log.record.call_args_list])

    def test_stop_waits_for_continuous_quiet_after_motion_and_read_gap(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        log = Mock()
        stream = PoseStream(self.arm, self.guard, self.jaw, log)
        state = self.arm.read_state
        start = self.clock

        def coast():
            elapsed = self.clock - start
            sample = replace(state(), joint_deg=self.snapshot.state.joint_deg + min(.70, elapsed))
            if .8 <= elapsed < .9:
                # 查询中点距上一帧仅 72 ms，实际回包已相隔 124 ms，不能据此认定静止。
                self.clock += .104
            return replace(sample, request_end_s=self.clock)

        self.arm.read_state = coast
        stream.verify_stop()
        self.assertGreaterEqual(self.clock - start, .852 + .15)
        self.assertLess(self.clock - start, 1.5)
        self.assertEqual(log.record.call_args.args[0], 'stop_confirmed')
        self.client.rm_get_arm_current_trajectory.assert_called_once()

    def test_one_late_feedback_skips_command_and_resamples(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        self.site.period = .1
        log = Mock()
        with PoseStream(self.arm, self.guard, self.jaw, log) as stream:
            stream.confirm('test', {})
            stream.baseline()
            stream.send(np.zeros(3), np.zeros(3))
            first = stream.last_sent
            # 重现现场整组耗时。虚拟时钟下其余读取耗时为零。
            self.delay_gripper(.106615805, .021715446)
            late = stream.read()
            with self.assertRaisesRegex(MotionSafetyError, '新鲜反馈'):
                stream.send(np.zeros(3), np.zeros(3))
            self.client.rm_movep_canfd.assert_called_once()
            new = stream.read()
            self.assertGreater(new.state.timestamp_s, late.jaw.timestamp_s)
            self.assertGreater(new.jaw.timestamp_s, late.jaw.timestamp_s)
            stream.send(np.zeros(3), np.zeros(3))
            self.assertAlmostEqual(stream.last_sent - first, .206615805)
        events = [c.args[0] for c in log.record.call_args_list]
        self.assertEqual(events[events.index('feedback_overrun'):][:4],
                         ['feedback_overrun', 'feedback', 'feedback_recovered', 'pose_command'])
        self.assertEqual(self.client.rm_movep_canfd.call_count, 2)
        self.client.rm_set_arm_stop.assert_not_called()

    def check_feedback_timeout(self, message, *delays):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        self.site.period = .1
        with self.assertRaisesRegex(HardwareTimeout, message):
            with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
                stream.confirm('test', {})
                stream.baseline()
                stream.send(np.zeros(3), np.zeros(3))
                self.delay_gripper(*delays)
                stream.move((self.snapshot.tcp, self.snapshot.rotation))
        self.client.rm_movep_canfd.assert_called_once()
        self.client.rm_set_arm_stop.assert_called_once()

    def test_repeated_overrun_stops(self):
        self.check_feedback_timeout('未及时恢复', .106616, .101)

    def test_recovery_exceeding_two_periods_stops(self):
        self.check_feedback_timeout('未及时恢复', .14, .07)

    def test_severe_overrun_stops_immediately(self):
        self.check_feedback_timeout('透传回读超时', .151)

    def test_late_query_does_not_compress_next_pose_interval(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        self.site.period = .1
        with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
            stream.confirm('test', {})
            stream.baseline()
            self.clock += .079
            stream.send(np.zeros(3), np.zeros(3))
            first = stream.last_sent
            stream.read()
            stream.send(np.zeros(3), np.zeros(3))
            self.assertAlmostEqual(stream.last_sent - first, .1)

    def test_only_shallow_top_seating_is_permitted(self):
        import mujoco
        from realman_rl_simtoreal.hardware.safety import InsertionGuard
        from realman_rl_simtoreal.preflight import InsertionSite

        self.site.geometry = InsertionSite().geometry
        guard = InsertionGuard(self.site, self.snapshot, .044)
        guard.check(self.q)
        for penetration, expected in [(.00005, 5), (.00045, 0)]:
            guard.check(self.q)
            guard.data.joint('target_free').qpos[2] += penetration
            mujoco.mj_fwdPosition(guard.model, guard.data)
            seat = guard.model.geom('4C2_baselink_collision').id
            indices = np.flatnonzero((guard.data.contact.geom == seat).any(axis=1))
            self.assertGreater(len(indices), 0)
            np.testing.assert_array_equal(guard.contacts.types(guard.data)[indices], expected)
            guard.data.contact[indices[0]].frame[:3] = [1, 0, 0]
            self.assertEqual(guard.contacts.types(guard.data)[indices[0]], 0)

    def test_magnitude_mode_keeps_signed_wrench_and_recovers(self):
        from realman_rl_simtoreal.hardware.servo import ToolForce
        from realman_rl_simtoreal.insertion import ContactGuide, ContactSettings, DOWN, Sensors

        self.site.force['contact_sign'] = 'magnitude'
        force = ToolForce(self.site)
        c = ContactSettings(magnitude_only=True, axial_step_m=.0001, period_s=.1)
        p = np.array([0., 0., .084])
        centers = np.array([[-.033, 0, .02], [.033, 0, .02]])
        guide = None
        for load, dz in [(0., -.0001), (-.675, -.00005), (.675, -.00005), (-1., 0.), (1.8, .0001), (0., -.0001)]:
            force.filtered[:] = [0., 0., load, 0., .01, 0.]
            s = Sensors(p, np.array(DOWN), p, .04, force.for_guide(), centers, np.stack([np.eye(3)] * 2),
                        self.site.geometry)
            self.assertEqual(s.wrench[2], load)
            guide = guide or ContactGuide.start(s, c)
            self.assertAlmostEqual(guide.update(s, guide.margins(s))[2], dz)
            self.assertFalse(guide.retract)
            self.assertEqual(guide.trim, 0.)

    def test_pending_tool_correction_is_not_commanded_twice(self):
        from realman_rl_simtoreal.control import rotation_matrix
        from realman_rl_simtoreal.insertion import ContactGuide, DOWN, Sensors

        g = self.site.geometry
        centers = np.array([[-.033, 0, .02], [.033, 0, .02]])
        reference = np.array([0., 0., .084])
        measured = rotation_matrix([0., .012, 0.]) @ DOWN
        s = Sensors(reference + [.0003, 0., 0.], measured, reference, .04, np.zeros(6), centers,
                    np.stack([np.eye(3)] * 2), g, np.array(DOWN))
        guide = ContactGuide.start(s)
        delta = guide.update(s, guide.margins(s))
        np.testing.assert_allclose(delta[[0, 1, 3, 4, 5]], 0., atol=1e-12)

    def test_raw_overload_stops_before_filter(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        with self.assertRaisesRegex(MotionSafetyError, '力矩超限'):
            with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
                stream.confirm('test', {})
                stream.baseline()
                stream.send(np.zeros(3), np.zeros(3))
                self.w[2] = 2.1
                self.delay_gripper(.055)  # 50 ms 周期，迟到帧仍检查未滤波过载
                stream.read()
        self.client.rm_set_arm_stop.assert_called_once()

    def test_no_second_command_without_new_feedback(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        with self.assertRaisesRegex(MotionSafetyError, '新鲜反馈'):
            with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
                stream.confirm('test', {})
                stream.baseline()
                stream.send(np.zeros(3), np.zeros(3))
                stream.send(np.zeros(3), np.zeros(3))
        self.client.rm_movep_canfd.assert_called_once()
        self.client.rm_set_arm_stop.assert_called_once()

    def test_stale_feedback_and_lost_grip(self):
        from realman_rl_simtoreal.hardware.servo import PoseStream

        with self.assertRaises(HardwareTimeout):
            with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
                stream.confirm('test', {})
                stream.baseline()
                self.clock += .1
                stream.send(np.zeros(3), np.zeros(3))
        self.client.rm_movep_canfd.assert_not_called()
        with self.assertRaisesRegex(MotionSafetyError, '夹持反馈越界'):
            with PoseStream(self.arm, self.guard, self.jaw, Mock()) as stream:
                stream.confirm('test', {})
                stream.baseline()
                stream.send(np.zeros(3), np.zeros(3))
                self.client.rm_get_gripper_state.return_value[1]['current_force'] = 0
                stream.read()
        self.client.rm_set_arm_stop.assert_called_once()

    def test_force_curve_and_wrench_reference(self):
        from realman_rl_simtoreal.control import rotation_matrix, transform_wrench
        from realman_rl_simtoreal.hardware.servo import ToolForce, force_settings
        from realman_rl_simtoreal.insertion import DOWN
        from tools.test_insertion_force import analyze

        site = self.site
        noise = np.zeros((100, 6))
        noise[::2, 0], noise[1::2, 0] = .001, -.001
        slope = np.array([.02, -.01, .01, .001, 0., .001])
        # 偏置、漂移在 SDK 工具系，旋转测量轴与移动参考点分开验算。
        bias = np.array([1., -.2, .3, .1, -.05, .01])
        samples = [noise + bias + a * slope for a in [0, 3, -3, 6, -6, 0]]
        report = analyze(site, samples[0], samples)
        self.assertTrue(report['compensate_pitch'])
        self.assertIsNone(force_settings(site, report).moment_arm_m)
        site.force['measurement_origin_tcp_m'] = [0., 0., -.256]
        self.assertEqual(force_settings(site, report).moment_arm_m, 0.)
        force = ToolForce(site, report)
        force.tare(samples[0])
        axes = rotation_matrix([0., 0., 1.8])
        tool = rotation_matrix([0., np.deg2rad(4.5), 0.]) @ DOWN
        load = np.array([.2, -.1, -.7, .03, .06, .005])
        raw, _ = force.update(axes @ tool, bias + 4.5 * slope + load)
        np.testing.assert_allclose(raw, load, atol=1e-12)
        # 从法兰移至插入端，力沿 X 的分量产生 -0.3 * Fx 的 Y 向附加力矩。
        expected = np.array([.2, -.1, -.7, 0., 0., .005])
        np.testing.assert_allclose(force.for_guide(), -.5 * expected, atol=1e-12)
        arm = np.array([.01, -.02, -.3])
        base = transform_wrench(load, axes @ tool, axes @ tool @ arm)
        task = transform_wrench(base, axes.T)
        np.testing.assert_allclose(task[:3], tool @ load[:3], atol=1e-12)
        np.testing.assert_allclose(task[3:], tool @ (load[3:] + np.cross(arm, load[:3])), atol=1e-12)
        np.testing.assert_allclose(transform_wrench(task, tool.T, -arm), load, atol=1e-12)
        with self.assertRaises(MotionSafetyError):
            force.update(axes @ rotation_matrix([0., .13, 0.]) @ DOWN, bias)
        rejected = analyze(site, samples[0], samples[:-1] + [samples[0] + 1])
        self.assertEqual(rejected['status'], 'force_test_failed')
        frozen = analyze(site, samples[0], [np.zeros_like(noise)] * 6)
        self.assertEqual(frozen['status'], 'force_test_failed')
        site.period = .1
        with self.assertRaises(MotionSafetyError):
            force_settings(site, report)

    def test_force_report_reuse_after_axial_geometry_correction(self):
        from realman_rl_simtoreal.hardware.servo import ToolForce, force_settings
        from realman_rl_simtoreal.preflight import InsertionSite
        from tools.test_insertion_force import analyze

        site = InsertionSite()
        current = site.geometry
        site.geometry = replace(current, tip_tcp=(0., 0., .023528))
        site.grip.update(held_feedback_raw=[580, 595], held_force_g=[1942, 2146])
        noise = np.zeros((50, 6))
        noise[::2, 2] = .002
        drift = np.array([.01, 0., .02, 0., .001, 0.])
        groups = [noise + d * drift for d in [0, 3, -3, 6, -6, 0]]
        report = analyze(site, noise, groups)
        original = copy.deepcopy(report)
        site = InsertionSite()
        fresh = analyze(site, noise, groups)
        self.assertTrue(report['compensate_pitch'])
        self.assertEqual(force_settings(site, report), force_settings(site, fresh))
        np.testing.assert_array_equal(ToolForce(site, report).curve, ToolForce(site, fresh).curve)
        self.assertEqual(report, original)

        for change in (dict(tip_tcp_m=[.001, 0., .023528]), dict(tip_tcp_m=[0., 0., float('nan')]),
                       dict(tip_tcp_m=None), dict(peg_m=[.02, .04, .07]), dict(held_feedback_raw=[100, 200]),
                       dict(held_force_g=[10, 20]), dict(held_feedback_raw=[580, 606]), dict(held_force_g=None),
                       dict(max_force_n=10.), dict(max_torque_nm=2.),
                       dict(period_s=.05), dict(alpha=.2), dict(calibration='different')):
            with self.subTest(change=change), self.assertRaises(MotionSafetyError):
                force_settings(site, dict(report, signature=report['signature'] | change))

    def test_force_sweep_and_rotated_insertion(self):
        from realman_rl_simtoreal.deployment import RunLog
        from tools.test_insertion_force import run_test

        root = self.patches.enter_context(TemporaryDirectory())
        log = RunLog(root)
        args = SimpleNamespace(execute=True, yaw_deg=None, camera_timeout_ms=10)
        report = run_test(self.site, self.arm, self.snapshot, self.jaw, log, args, None)
        self.assertEqual(report['status'], 'force_test_passed')
        self.assertFalse(report['compensate_pitch'])
        log.finish(**report)
        report = json.loads(log.summary_path.read_text())
        self.assertAlmostEqual(report['send_interval_s']['p95_s'], .05)
        np.testing.assert_allclose(self.arm.read_state().controller_pose_m_rad[:3], self.snapshot.tcp, atol=1e-5)
        self.check_insertion(report, gap=.025, yaw=30.)

    def test_slow_push_before_retry(self):
        from realman_rl_simtoreal.hardware.servo import task_pitch
        from tools.test_insertion_force import analyze

        self.site.period = .1
        noise = np.zeros((100, 6))
        noise[::2, 0] = .002
        report = analyze(self.site, noise, [noise] * 6)
        measure = self.client.rm_get_force_data.side_effect

        def edge_load():
            tcp, tool = self.guard.kin.fk(self.q)
            tip = tcp + tool @ self.site.geometry.tip_tcp
            self.w[0] = .2 if tip[2] < .001 and abs(task_pitch(tool)) > .04 else 0.
            return measure()

        self.client.rm_get_force_data.side_effect = edge_load
        rows = self.check_insertion(report, gap=.017, yaw=-25.)
        self.assertAlmostEqual(rows[0]['gap_m'], .017)
        self.assertTrue(any(r['push'] for r in rows))
        self.assertFalse(any(r['retry'] for r in rows))
        self.assertGreater(rows[-1]['gap_m'], .021)

    def test_push_lifts_once_before_reversing_and_before_inserting(self):
        from realman_rl_simtoreal.hardware.servo import task_pitch
        from tools.test_insertion_force import analyze

        self.site.period = .1
        noise = np.zeros((100, 6))
        noise[::2, 0] = .002
        report = analyze(self.site, noise, [noise] * 6)
        measure = self.client.rm_get_force_data.side_effect

        def opposite_edge_load():
            # 第一次推拨无进展，换向后才测到有效横向力。
            tcp, tool = self.guard.kin.fk(self.q)
            tip = tcp + tool @ self.site.geometry.tip_tcp
            self.w[0] = .2 if tip[2] < .001 and task_pitch(tool) < -.04 else 0.
            return measure()

        self.client.rm_get_force_data.side_effect = opposite_edge_load
        rows = self.check_insertion(report, gap=.017, yaw=-25.)
        pushing = np.array([r['push'] and not r['retract'] for r in rows])
        ends = np.flatnonzero(pushing[:-1] & ~pushing[1:])
        self.assertEqual([rows[i]['direction'] for i in ends], [1, -1])
        tip = np.array([r['tip_task_m'] for r in rows])
        tool = np.array([r['tool_task'] for r in rows])
        for start in ends:
            turn = next(i for i in range(start + 1, len(rows)) if abs(tool[i, 2, 0] - tool[start, 2, 0]) > 1e-5)
            upright = next(i for i in range(turn, len(rows)) if abs(tool[i, 2, 0]) < .002)
            # 先纯上抬，直到回正都不能再次抬升或提前下压。
            np.testing.assert_allclose(tip[start:turn, :2] - tip[start, :2], 0., atol=2e-6)
            np.testing.assert_allclose(tool[start:turn] - tool[start], 0., atol=2e-6)
            self.assertTrue(np.all(np.diff(tip[start:turn, 2]) >= -2e-6))
            self.assertAlmostEqual(tip[turn - 1, 2] - tip[start, 2], .003, delta=.00035)
            self.assertLess(np.ptp(tip[turn - 1:upright + 1, 2]), .00005)
            lowest = min(r['clearance_mm'] for r in rows[turn - 1:upright + 1])
            self.assertGreater(lowest, self.site.geometry.height * 1000 + 1.5)

    def check_insertion(self, report, gap, yaw, completion='near_bottom', outside='n'):
        from realman_rl_simtoreal.control import rotation_matrix
        from realman_rl_simtoreal.deployment import RunLog, run_insertion
        from realman_rl_simtoreal.preflight import fuse_sides

        args = SimpleNamespace(execute=True, camera_timeout_ms=10)
        angle = np.deg2rad(yaw)
        axis = rotation_matrix([0., 0., angle])[:, 0]
        g = self.site.geometry
        center = np.array([.36, .02, self.site.table + g.height / 2])
        pair = [(center + sign * axis * (g.edge + gap) / 2, angle, 1.) for sign in (-1, 1)]
        vision = fuse_sides(self.site, [pair] * 12)
        log = RunLog(self.patches.enter_context(TemporaryDirectory()))
        with patch('realman_rl_simtoreal.deployment.print_json'), \
             patch('realman_rl_simtoreal.deployment.RealSenseCamera'), \
             patch('realman_rl_simtoreal.deployment.warm_up_vision'), \
             patch('realman_rl_simtoreal.deployment.observe_insertion', return_value=vision) as observe, \
             patch('builtins.input', side_effect=['y', 'n', outside]):
            result = run_insertion(self.site, self.arm, self.snapshot, self.jaw, log, args, report)
        log.finish(**result)
        observe.assert_called_once()
        self.assertEqual(result['status'], 'operator_confirmed')
        self.assertEqual(result['operator']['out_of_bounds'], outside == 'y')
        self.assertEqual(result['completion'], completion)
        self.assertGreaterEqual(result['depth_mm'], 38)
        self.assertGreaterEqual(result['hold_s'], .5)
        self.client.rm_movel.assert_not_called()
        self.assertFalse(any('set_gripper' in call[0] for call in self.client.method_calls))
        rows = [r for r in log._events if r['event'] == 'insertion']
        axes = vision[0].axes
        for key in ('wrench_base', 'wrench_task'):
            self.assertEqual(len(rows[0][key]), 6)
        base = np.array([r['wrench_base'] for r in rows]).reshape(-1, 2, 3)
        task = np.array([r['wrench_task'] for r in rows]).reshape(-1, 2, 3)
        np.testing.assert_allclose(base @ axes, task, atol=1e-12)
        return rows
