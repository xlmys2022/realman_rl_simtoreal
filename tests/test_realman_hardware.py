"""使用模拟 SDK 回包验证 RML63II-6FB 默认只读与运动保护。"""

from contextlib import ExitStack
from ctypes import Structure, c_int
from dataclasses import replace
from itertools import product
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from realman_rl_simtoreal.hardware import HardwareError, HardwareTimeout
from realman_rl_simtoreal.hardware.cartesian_servo import RealManCartesianServo
from realman_rl_simtoreal.hardware.gripper import RealManGripper
from realman_rl_simtoreal.hardware.realman import RealManArm
from realman_rl_simtoreal.monitoring.communication_monitor import CommunicationPublisher
from realman_rl_simtoreal.robot.realman_config import REALMAN_HARDWARE
from realman_rl_simtoreal.hardware.safety import GripperLimits, GripperOpeningLimits, MotionLimits, MotionSafetyError


class RobotInfo(Structure):
    _fields_ = [(name, c_int) for name in ("arm_model", "force_type", "arm_dof", "robot_controller_version")]


class ArmTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.handle = object()
        self.client.rm_create_robot_arm.return_value = SimpleNamespace(id=1)
        self.client.rm_delete_robot_arm.return_value = 0
        self.client.rm_get_arm_run_mode.return_value = (0, 1)
        self.client.rm_get_current_work_frame.return_value = (0, {"name": "Base", "pose": [0]*6})
        self.client.rm_get_current_tool_frame.return_value = (0, {"name": "Arm_Tip", "pose": [0]*6})
        dh = REALMAN_HARDWARE.controller_dh
        self.client.rm_get_DH_data.return_value = (
            0, dict(a=dh.a_m, d=dh.d_m, alpha=dh.alpha_deg, offset=dh.offset_deg))
        self.client.rm_get_current_arm_state.return_value = (
            0, {"joint": [0]*6, "pose": [-0.017, 0., 1.0892, 0., 0., 0.],
                "err": {"err_len": 1, "err": ["0"]}})
        self.client.rm_get_gripper_state.return_value = (
            0, {"status": 1, "enable_state": 1, "actpos": 421, "current_force": 90,
                "temperature": 25, "mode": 3, "error": 0})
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

        sdk = SimpleNamespace(RoboticArm=Mock(return_value=self.client), rm_robot_info_t=RobotInfo,
                              rm_get_robot_info=identify, rm_force_type_e=SimpleNamespace(RM_MODEL_RM_ISF_E=3))
        sdk_patch = patch("realman_rl_simtoreal.hardware.sdk._load_sdk", return_value=sdk)
        sdk_patch.start()
        self.addCleanup(sdk_patch.stop)

        tcp = np.eye(4)
        tcp[2, 3] = 0.1
        self.limits = MotionLimits((-0.10, -0.10, 1.10), (0.10, 0.10, 1.30),
                                   tcp, 10, 0.025, 0.02, 0.5)
        self.gripper_limits = GripperLimits(30, 40, 120, (998, 1002), (239, 243), -2,
                                            (70, 200), .5)
        self.target = np.array([-0.012, 0., 1.1892])

    def arm(self, *, motion=False, limits=None, monitor=None):
        return RealManArm("192.0.2.1", timeout_ms=180, enable_motion=motion,
                          limits=limits if limits is not None else self.limits, confirm=self.confirm, monitor=monitor)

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
                arm.move_linear_tcp(self.target, speed_pct=3)
            with self.assertRaises(MotionSafetyError):
                RealManGripper(arm, limits=self.gripper_limits).open_max()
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
        origin = np.array([-.017, 0., 1.1892])
        self.client.rm_get_current_tool_frame.return_value = (0, {'name': 'Grip_plus', 'pose': [0., 0., .1, 0., 0., 0.]})
        self.client.rm_get_current_arm_state.return_value[1]['pose'] = [*origin, 0., 0., 0.]
        self.client.rm_set_gripper_position.return_value = 0
        model = SimpleNamespace(
            table_height=0., base_position=np.zeros(3), segment_rejection=lambda *_: None,
            kinematics=SimpleNamespace(fk=lambda _: (origin, np.eye(3)),
                                       solve_ik=lambda *args, **kwargs: SimpleNamespace(success=True, q=np.zeros(6))),
        )
        gaps = SimpleNamespace(path='fixture', opening_uses_closing=False,
                               gap_from_feedback=lambda *_: .06, command_for_gap=lambda *_: 400,
                               gap_from_command=lambda *_: .058)
        baseline = {}
        for period, ack, enabled in product((.05, .1), (0, -2), (False, True)):
            with self.subTest(period=period, ack=ack, monitor=enabled), ExitStack() as stack:
                self.client.reset_mock()
                self.client.rm_movel.return_value = ack
                clock = [1.]

                def wait(seconds):
                    clock[0] += seconds

                def query(method):
                    clock[0] += .002
                    return method.return_value

                for module in ('realman', 'gripper', 'communication', 'cartesian_servo'):
                    stack.enter_context(patch(f'realman_rl_simtoreal.hardware.{module}.monotonic', lambda: clock[0]))
                stack.enter_context(patch('realman_rl_simtoreal.hardware.communication.sleep', wait))
                publisher = None
                sock = Mock()
                monitor_module = 'realman_rl_simtoreal.monitoring.communication_monitor'
                if enabled:
                    stack.enter_context(patch(monitor_module + '.monotonic', lambda: clock[0]))
                    with patch(monitor_module + '.socket.socket', return_value=sock):
                        publisher = CommunicationPublisher('/tmp/fake-monitor.sock', ip='192.0.2.1',
                                                           stage='ppo_reach', period_s=period)
                    stack.callback(publisher.close)
                sdk_clock = Mock(side_effect=(lambda: clock[0]) if enabled else AssertionError('monitor touched clock'))
                stack.enter_context(patch('realman_rl_simtoreal.hardware.sdk.monotonic', sdk_clock))
                for name in ('rm_get_current_arm_state', 'rm_get_gripper_state', 'rm_get_arm_current_trajectory'):
                    method = getattr(self.client, name)
                    method.side_effect = lambda call=method: query(call)

                record = Mock()

                def emit(event, **values):
                    record(event, **values)
                    if publisher is not None:
                        publisher.record(dict(event=event, monotonic_s=clock[0], **values))

                arm = stack.enter_context(self.arm(motion=True, monitor=publisher))
                servo = RealManCartesianServo(
                    arm, self.limits, self.gripper_limits, 3, gaps, model, table_z_m=0.,
                    period_s=period, tolerance_s=.02, max_skipped_cycles=1, reference_period_s=.05,
                    request_speed_m_s=.005, joint_step_rad=.01, initial_width_m=.06,
                    initial_gap_tolerance_m=.001, jaw_margin_m=.001, jaw_step_m=.003, record=emit, monitor=publisher,
                )
                live = arm.motion_snapshot()
                servo.preflight(live)
                sample, _, _ = servo.read_initial(live)
                servo.start_clock(sample)
                prelude = list(self.client.mock_calls)
                self.client.mock_calls.clear()
                target = origin + [.00009, 0., 0.]
                request = dict(cycle=0, scheduled_s=sample.timestamp_s, tcp_candidate_base_m=target, jaw_target_m=.058)
                if ack == 0:
                    feedback = servo.advance(**request)
                    np.testing.assert_array_equal(feedback.tcp_reference_base_m, target)
                    np.testing.assert_allclose(feedback.tcp_base_m, origin, atol=1e-12)
                    sdk_calls = [call[0] for call in self.client.mock_calls]
                    self.assertEqual(sdk_calls[:5], ['rm_movel', 'rm_set_gripper_position',
                        'rm_get_current_arm_state', 'rm_get_gripper_state', 'rm_get_arm_current_trajectory'])
                    self.client.rm_set_gripper_position.assert_called_once_with(400, False, 1)
                    feedback_row = record.call_args.kwargs
                    self.assertEqual(feedback_row['cycle'], 1)
                    self.assertEqual(feedback_row['tcp_delta_base_m'], [0., 0., 0.])
                else:
                    with self.assertRaises(HardwareTimeout):
                        servo.advance(**request)
                    servo.stop_and_hold('test_fault', fault=True)
                    self.client.rm_set_arm_stop.assert_called_once_with()
                    self.client.rm_set_gripper_position.assert_not_called()
                self.client.rm_movel.assert_called_once_with([*target, 0., 0., 0.], 3, 0, 0, 0)
                arm.close()
                actual = prelude + list(self.client.mock_calls), record.call_args_list
                if not enabled:
                    baseline[period, ack] = actual
                    sdk_clock.assert_not_called()
                    continue
                self.assertEqual(actual, baseline[period, ack])
                publisher.close()
                rows = [json.loads(call.args[0]) for call in sock.sendto.call_args_list]
                move = [row for row in rows if row.get('operation') == 'rm_movel']
                self.assertEqual([row['kind'] for row in move], ['sdk_begin', 'sdk_end'])
                self.assertEqual(move[0]['call_id'], move[1]['call_id'])
                self.assertEqual(move[1]['code'], ack)
                self.assertEqual((move[1]['epoch'], move[1]['cycle']), (1, 0))
                self.assertEqual(move[1]['outcome'], 'ok' if ack == 0 else 'timeout')
                if ack == 0:
                    reads = [row for row in rows if row['kind'] == 'sdk_end' and row['cycle'] == 1]
                    self.assertEqual([row['operation'] for row in reads[:3]],
                                     ['rm_get_current_arm_state', 'rm_get_gripper_state',
                                      'rm_get_arm_current_trajectory'])
                    self.assertLessEqual(reads[0]['t'], reads[1]['started_s'])
                    self.assertTrue(any(row['kind'] == 'span' and row['name'] == 'wait_read' for row in rows))
                else:
                    stop = next(row for row in rows if row.get('operation') == 'rm_set_arm_stop')
                    self.assertIsNone(stop['cycle'])

    def test_sdk_observer_exceptions_never_repeat_a_command_or_hide_its_failure(self):
        monitor = Mock()
        monitor.sdk_begin.side_effect = [OSError('observer failed'), *range(1, 20)]
        monitor.sdk_end.side_effect = RuntimeError('observer failed after call')
        with self.arm(motion=True, monitor=monitor) as arm:
            self.client.rm_movel.return_value = -2
            with self.assertRaises(HardwareTimeout):
                arm._send_linear_pose(np.zeros(6), 3)
        self.client.rm_movel.assert_called_once()
        self.client.rm_create_robot_arm.assert_called_once()
        self.client.rm_delete_robot_arm.assert_called_once()

    def test_enabling_motion_requires_site_limits(self):
        with self.assertRaisesRegex(ValueError, "MotionLimits"):
            RealManArm("192.0.2.1", enable_motion=True)

    def test_enabling_motion_alone_does_not_approve_arm_or_gripper(self):
        with RealManArm("192.0.2.1", enable_motion=True, limits=self.limits) as arm:
            with self.assertRaisesRegex(MotionSafetyError, "未获人工确认"):
                arm.move_linear_tcp(self.target, speed_pct=3)
            with self.assertRaisesRegex(MotionSafetyError, "未获人工确认"):
                RealManGripper(arm, limits=self.gripper_limits).open_max()
        self.client.rm_movel.assert_not_called()
        self.client.rm_set_gripper_release.assert_not_called()

    def test_collision_disabled_and_changed_pose_after_confirmation_prevent_movement(self):
        with self.arm(motion=True) as arm:
            self.client.rm_get_collision_stage.return_value = (0, 0)
            with self.assertRaisesRegex(MotionSafetyError, "碰撞防护关闭"):
                arm.move_linear_tcp(self.target, speed_pct=3)
            self.confirm.assert_not_called()
            self.client.rm_get_collision_stage.return_value = (0, 4)
            first = arm.read_state()
            with patch.object(arm, "read_state", side_effect=(first, self.translated_state(first, time_offset=.3))):
                with self.assertRaisesRegex(MotionSafetyError, "人工确认期间"):
                    arm.move_linear_tcp(self.target, speed_pct=3)
        self.client.rm_movel.assert_not_called()
        self.client.rm_set_arm_stop.assert_not_called()

    def test_workspace_speed_increment_and_frame_reject_before_motion(self):
        with self.arm(motion=True) as arm:
            for target, speed, message in (
                ((0.4, 0, 1.1892), 3, "工作空间"),
                (self.target, 8, "现场限速"),
                (self.target, 11, "速度百分比"),
                ((0.05, 0, 1.1892), 3, "单次 TCP 位移"),
            ):
                with self.subTest(message=message), self.assertRaisesRegex(MotionSafetyError, message):
                    arm.move_linear_tcp(target, speed_pct=speed)
            self.client.rm_get_current_work_frame.return_value = (0, {"pose": [0.1, 0, 0, 0, 0, 0]})
            with self.assertRaisesRegex(MotionSafetyError, "工作系为 Base"):
                arm.move_linear_tcp(self.target, speed_pct=3)
        self.client.rm_movel.assert_not_called()
        self.client.rm_set_arm_stop.assert_not_called()

    def translated_state(self, first, *, time_offset, dx_m=0.005):
        pose = first.controller_pose_m_rad.copy()
        pose[0] += dx_m
        flange = first.T_base_flange.copy()
        flange[0, 3] += dx_m
        return replace(first, controller_pose_m_rad=pose, T_base_flange=flange,
                       request_start_s=first.request_start_s + time_offset,
                       request_end_s=first.request_end_s + time_offset)

    def test_guarded_linear_motion_sends_only_fixed_pose_tcp_translation(self):
        with self.arm(motion=True) as arm:
            first = arm.read_state()
            last = self.translated_state(first, time_offset=0.3)
            with patch.object(arm, "read_state", side_effect=(first, first, last)):
                self.assertIs(arm.move_linear_tcp(self.target, speed_pct=3), last)
        args = self.client.rm_movel.call_args.args
        np.testing.assert_allclose(args[0], [-0.012, 0., 1.0892, 0., 0., 0.], atol=1e-12)
        self.assertEqual(args[1:], (3, 0, 0, 0))
        self.confirm.assert_called_once()
        self.client.rm_set_arm_stop.assert_not_called()

    def test_submillimeter_move_requires_explicit_tolerance_and_confirmation(self):
        with self.arm(motion=True) as arm:
            first = arm.read_state()
            last = self.translated_state(first, time_offset=0.05, dx_m=0.0002)
            target = (last.T_base_flange @ self.limits.T_flange_tcp)[:3, 3]
            with patch.object(arm, "read_state", return_value=first):
                self.assertIs(arm.move_linear_tcp(target, speed_pct=1), first)
                self.client.rm_movel.assert_not_called()
                self.confirm.return_value = False
                with self.assertRaises(MotionSafetyError):
                    arm.move_linear_tcp(target, speed_pct=1, position_tolerance_m=0.00005)
                self.client.rm_movel.assert_not_called()
            self.confirm.return_value = True
            report = Mock()
            with patch.object(arm, "read_state", side_effect=(first, first, last)):
                self.assertIs(arm.move_linear_tcp(target, speed_pct=1, position_tolerance_m=0.00005,
                                                  report=report), last)
        self.client.rm_movel.assert_called_once()
        np.testing.assert_allclose(report.call_args.args[0]["measured_delta_m"], [0.0002, 0., 0.])

    def test_live_grip_plus_pose_is_used_without_applying_tcp_twice(self):
        self.client.rm_get_current_tool_frame.return_value = (0, {"name": "Grip_plus", "pose": [0, 0, .10, 0, 0, 0]})
        raw = self.client.rm_get_current_arm_state.return_value[1]
        raw["pose"][2] += .10
        with self.arm(motion=True) as arm:
            first = arm.read_state()
            last = self.translated_state(first, time_offset=.3)
            with patch.object(arm, "read_state", side_effect=(first, first, last)):
                arm.move_linear_tcp(self.target, speed_pct=3)
        np.testing.assert_allclose(self.client.rm_movel.call_args.args[0], [-.012, 0, 1.1892, 0, 0, 0], atol=1e-12)

    def test_measured_overspeed_attempts_stop(self):
        with self.arm(motion=True) as arm:
            first = arm.read_state()
            fast = self.translated_state(first, time_offset=0.01)
            with patch.object(arm, "read_state", side_effect=(first, first, fast)):
                with self.assertRaisesRegex(MotionSafetyError, "线速度超限"):
                    arm.move_linear_tcp(self.target, speed_pct=3)
        self.client.rm_set_arm_stop.assert_called_once()

    def test_path_deviation_or_lost_hold_attempts_stop(self):
        with self.arm(motion=True) as arm:
            first = arm.read_state()
            last = self.translated_state(first, time_offset=.3)
            last.T_base_flange[1, 3] += .003
            last.controller_pose_m_rad[1] += .003
            with patch.object(arm, "read_state", side_effect=(first, first, last)):
                with self.assertRaisesRegex(MotionSafetyError, "偏离"):
                    arm.move_linear_tcp(self.target, speed_pct=3)
        self.client.rm_set_arm_stop.assert_called_once()
        self.client.rm_set_arm_stop.reset_mock()
        with self.arm(motion=True) as arm:
            first = arm.read_state()
            last = self.translated_state(first, time_offset=.3)
            guard = Mock(side_effect=(None, MotionSafetyError("lost grip")))
            with patch.object(arm, "read_state", side_effect=(first, first, last)):
                with self.assertRaisesRegex(MotionSafetyError, "lost grip"):
                    arm.move_linear_tcp(self.target, speed_pct=3, action="lift", interlock=guard)
        self.client.rm_set_arm_stop.assert_called_once()

    def test_uncertain_motion_ack_stops_and_latches_guard(self):
        self.client.rm_movel.return_value = -2
        with self.arm(motion=True) as arm:
            with self.assertRaises(HardwareTimeout):
                arm.move_linear_tcp(self.target, speed_pct=3)
            with self.assertRaisesRegex(MotionSafetyError, "锁定"):
                arm.move_linear_tcp(self.target, speed_pct=3)
        self.client.rm_movel.assert_called_once()
        self.client.rm_set_arm_stop.assert_called_once()

    def test_motion_completion_deadline_stops(self):
        limits = replace(self.limits, completion_timeout_s=0.005)
        with self.arm(motion=True, limits=limits) as arm:
            with self.assertRaisesRegex(HardwareTimeout, "直线平移超时"):
                arm.move_linear_tcp(self.target, speed_pct=3)
        self.client.rm_movel.assert_called_once()
        self.client.rm_set_arm_stop.assert_called_once()

    def test_unsafe_readback_attempts_stop_and_reports_failed_stop(self):
        self.client.rm_set_arm_stop.return_value = -1
        with self.arm(motion=True) as arm:
            first = arm.read_state()
            unsafe = replace(first, error_codes=(5,))
            with patch.object(arm, "read_state", side_effect=(first, first, unsafe)):
                with self.assertRaisesRegex(MotionSafetyError, "未确认轨迹停止"):
                    arm.move_linear_tcp(self.target, speed_pct=3)
        self.client.rm_set_arm_stop.assert_called_once()

    def gripper_reply(self, mode, opening, force=0):
        return 0, dict(self.client.rm_get_gripper_state.return_value[1], mode=mode,
                       actpos=opening, current_force=force)

    def test_gripper_uses_speed_and_force_commands_and_checks_readback(self):
        closed = self.gripper_reply(3, 350)
        opened = self.gripper_reply(1, 1001)
        holding = self.gripper_reply(6, 241, 111)
        self.client.rm_get_gripper_state.side_effect = (closed, closed, opened, opened,
                                                        opened, opened, holding, holding, holding)
        with self.arm(motion=True) as arm:
            jaw = RealManGripper(arm, limits=self.gripper_limits)
            self.assertEqual(jaw.open_max().opening_raw, 1001)
            self.assertEqual(jaw.close_on_object().opening_raw, 241)
            self.assertEqual(jaw.require_holding().force_g, 111)
        self.assertEqual([call.args[0] for call in self.confirm.call_args_list], ["open", "close"])
        self.client.rm_set_gripper_release.assert_called_once_with(30, False, 1)
        self.client.rm_set_gripper_pick.assert_called_once_with(40, 120, False, 1)
        self.client.rm_set_gripper_position.assert_not_called()

    def test_opening_only_requires_confirmation_and_does_not_allow_gripping(self):
        closed = self.gripper_reply(6, -2, 702)
        opened = self.gripper_reply(1, 999)
        self.client.rm_get_gripper_state.side_effect = (closed, closed, opened, opened)
        limits = GripperOpeningLimits(30, (999, 1001), .5)
        with self.arm(motion=True) as arm:
            jaw = RealManGripper(arm, limits=limits)
            with self.assertRaisesRegex(MotionSafetyError, "GripperLimits"):
                jaw.close_on_object()
            with self.assertRaisesRegex(MotionSafetyError, "GripperLimits"):
                jaw.require_holding()
            self.assertEqual(jaw.open_max().opening_raw, 999)
        self.confirm.assert_called_once()
        self.assertEqual(self.confirm.call_args.args[0], "open")
        self.client.rm_set_gripper_release.assert_called_once_with(30, False, 1)
        self.client.rm_set_gripper_pick.assert_not_called()

    def test_empty_grip_or_lost_ack_latches_the_session_without_auto_open(self):
        opened = self.gripper_reply(1, 1001)
        empty = self.gripper_reply(2, 1)
        empty_under_force = self.gripper_reply(6, -2, 111)
        for answer, state in ((0, empty), (0, empty_under_force), (-2, empty)):
            with self.subTest(sdk_answer=answer, mode=state[1]["mode"]), self.arm(motion=True) as arm:
                self.client.rm_get_gripper_state.side_effect = (opened, opened, state)
                self.client.rm_set_gripper_pick.return_value = answer
                with self.assertRaisesRegex(MotionSafetyError, "本会话已锁定"):
                    RealManGripper(arm, limits=self.gripper_limits).close_on_object()
                with self.assertRaisesRegex(MotionSafetyError, "锁定"):
                    arm.move_linear_tcp(self.target, speed_pct=3)
        self.client.rm_set_gripper_release.assert_not_called()
        self.client.rm_movel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
