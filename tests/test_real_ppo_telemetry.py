"""离线覆盖 PPO 真机遥测的 50 ms 调度、超时和不健康回包。"""

import json
from pathlib import Path
from select import select
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from realman_rl_simtoreal.monitoring.communication import collect_communication_telemetry
from realman_rl_simtoreal.monitoring.communication_monitor import (
    CommunicationPublisher, _HISTORY_CALLS, _History, _PUBLISH_QUEUE, _Receiver,
)
from realman_rl_simtoreal.hardware import HardwareTimeout
from realman_rl_simtoreal.hardware.communication import FeedbackCycle
from realman_rl_simtoreal.hardware.sdk import RealManConnection
from realman_rl_simtoreal.monitoring.run_log import RunLog
from realman_rl_simtoreal.robot.state import ArmState, GripperState


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def wait(self, duration):
        self.now += duration


class Arm:
    identity = {"model": "RML63II-6FB"}

    def __init__(self, clock, delays, *, collision_stage=4, error_codes=()):
        self.clock = clock
        self.delays = iter(delays)
        self.collision_stage = collision_stage
        self.error_codes = error_codes
        self.query_starts = []

    def read_state(self):
        began = self.clock()
        self.query_starts.append(began)
        delay = next(self.delays)
        if delay is None:
            raise HardwareTimeout("test timeout")
        self.clock.wait(delay)
        return ArmState(np.zeros(6), np.zeros(6), np.eye(4), self.error_codes, began, self.clock())

    @staticmethod
    def read_frames():
        return {"work": {"name": "Base"}, "tool": {"name": "Grip_plus"}}

    def read_collision_stage(self):
        return self.collision_stage

    @staticmethod
    def read_max_line_speed():
        return 0.25


class Jaw:
    def __init__(self, clock, delays, *, online=True):
        self.clock = clock
        self.delays = iter(delays)
        self.online = online
        self.query_starts = []

    def read_state(self):
        began = self.clock()
        self.query_starts.append(began)
        self.clock.wait(next(self.delays))
        return GripperState(self.online, True, 1001, 0, 24, 1, 0, (began + self.clock()) / 2)


class PpoTelemetryTests(unittest.TestCase):
    def test_measures_host_pair_on_absolute_50_ms_grid(self):
        clock = Clock()
        arm = Arm(clock, [0.004]*3)
        jaw = Jaw(clock, [0.008]*3)
        report = collect_communication_telemetry(arm, jaw, cycles=3, clock=clock, wait=clock.wait)
        self.assertEqual(report["control_period_s"], 0.05)
        self.assertEqual(report["scope"], "read_only_host_polling")
        np.testing.assert_allclose(arm.query_starts, [0., .05, .10])
        self.assertEqual(report["summary"]["healthy_on_time_coverage"], 1.)
        self.assertTrue(report["summary"]["read_only_check_passed"])
        first = report["cycles"][0]
        self.assertEqual(first["arm"]["T_base_flange"], np.eye(4).tolist())
        self.assertEqual(first["gripper"]["opening_raw"], 1001)
        np.testing.assert_allclose(first["arm"]["request_window_s"], [0., .004])
        np.testing.assert_allclose(first["gripper"]["host_call_window_s"], [.004, .012])
        self.assertAlmostEqual(first["midpoint_skew_s"], .006)
        self.assertAlmostEqual(report["summary"]["pair_window"]["max_s"], .012)
        json.dumps(report, allow_nan=False)

    def test_overrun_skips_missed_release_slots_and_does_not_replay_queries(self):
        clock = Clock()
        arm = Arm(clock, [.12, .002])
        jaw = Jaw(clock, [.003])
        report = collect_communication_telemetry(arm, jaw, cycles=4, clock=clock, wait=clock.wait)
        self.assertEqual([row["status"] for row in report["cycles"]],
                         ["sampled", "skipped", "skipped", "sampled"])
        np.testing.assert_allclose(arm.query_starts, [0., .15])
        np.testing.assert_allclose(jaw.query_starts, [.152])
        self.assertEqual(report["cycles"][0]["gripper"]["error"], "arm_query_overran")
        self.assertEqual(report["summary"]["overrun_cycles"], 1)
        self.assertEqual(report["summary"]["healthy_on_time_coverage"], .25)
        self.assertFalse(report["summary"]["read_only_check_passed"])

    def test_preserves_errors_and_offline_state_without_calling_any_motion_interface(self):
        clock = Clock()
        arm = Arm(clock, [None, .003], collision_stage=0, error_codes=(42,))
        jaw = Jaw(clock, [.002, .002], online=False)
        report = collect_communication_telemetry(arm, jaw, cycles=2, clock=clock, wait=clock.wait)
        self.assertIn("HardwareTimeout", report["cycles"][0]["arm"]["error"])
        self.assertFalse(report["cycles"][0]["gripper"]["online"])
        self.assertIn("health_error", report["cycles"][0]["gripper"])
        self.assertEqual(report["cycles"][1]["arm"]["error_codes"], (42,))
        self.assertEqual(report["summary"]["paired_cycles"], 1)
        self.assertEqual(report["summary"]["healthy_on_time_cycles"], 0)
        self.assertFalse(report["summary"]["controller_guards_reported"])


class CommunicationMonitorTests(unittest.TestCase):
    def test_publisher_and_disabled_deployment_import_without_tk_or_sdk(self):
        code = """
import sys
from realman_rl_simtoreal.apps import real_grasp
assert 'realman_rl_simtoreal.monitoring.communication_monitor' not in sys.modules
from realman_rl_simtoreal.monitoring.communication_monitor import CommunicationPublisher
assert all(name not in sys.modules for name in ('tkinter', '_tkinter', 'Robotic_Arm'))
"""
        command = [sys.executable, '-IB']
        result = subprocess.run([*command, '-c', code], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([*command, '-m', 'realman_rl_simtoreal.monitoring.communication_monitor', '--help'],
                                cwd='/tmp', capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--socket', result.stdout)

    def test_timing_uses_real_waits_and_deadline_checks_without_changing_run_log(self):
        clock = Clock()
        clock.now = 1.
        transport = Mock()
        module = 'realman_rl_simtoreal.monitoring.communication_monitor'
        with (TemporaryDirectory() as root, patch(module + '.socket.socket', return_value=transport),
              patch(module + '.monotonic', clock),
              patch('realman_rl_simtoreal.hardware.communication.monotonic', clock),
              patch('realman_rl_simtoreal.hardware.communication.sleep', clock.wait),
              patch('realman_rl_simtoreal.monitoring.run_log.monotonic', clock)):
            monitor = CommunicationPublisher('/tmp/fake-monitor.sock', ip='192.0.2.1', stage='ppo', period_s=.05)
            log = RunLog(root, monitor=monitor)
            plain = RunLog(root)
            log.stage('ppo_reach')
            plain.stage('ppo_reach')

            def record(name, **values):
                log.record(name, **values)
                plain.record(name, **values)

            feedback = FeedbackCycle(Mock(), 80, period_s=.05, tolerance_s=.02, max_skipped_cycles=1,
                                     record=record, monitor=monitor)

            def sample(*, ik_fraction, cycle, release_s=None):
                start = clock()
                clock.wait(.035 if cycle == 1 else .004)
                stamp = feedback.publish(started_s=start, ready_s=clock(), release_s=release_s, request_start_s=start)
                record('feedback', cycle=cycle, pair_latency_s=.004, sample_timestamp_s=stamp, midpoint_skew_s=.002)
                return stamp, None

            start, _ = feedback.read_initial(sample)
            feedback.start(start)
            monitor.measure('inference', clock.wait, .002)
            lead, until = feedback.send_window(start)
            feedback.read_next(sample, lead, 1.)
            log.stage('pregrasp')
            plain.stage('pregrasp')
            start, _ = feedback.read_initial(sample)
            feedback.start(start)
            log.finish('example')
            plain.finish('example')
            monitor.close()
            self.assertEqual((log.directory / 'trace.jsonl').read_bytes(), (plain.directory / 'trace.jsonl').read_bytes())
            self.assertEqual(log.summary['events'], plain.summary['events'])

        history = _History()
        history.ingest([json.loads(call.args[0]) for call in transport.sendto.call_args_list])
        misses = [row for row in history.events if row.get('name') == 'feedback_missed']
        self.assertEqual(len(misses), 1)
        self.assertTrue(misses[0]['values']['deadline_exceeded'])
        self.assertAlmostEqual(misses[0]['deadline_s'], 1.074)
        self.assertEqual({row['epoch'] for row in history.events if row.get('name') == 'feedback'}, {1, 2})
        span = next(row for row in history.events if row.get('name') == 'inference')
        self.assertAlmostEqual(span['t'] - span['started_s'], .002)
        self.assertAlmostEqual(next(row for row in history.events if row['kind'] == 'budget')['send_until_s'], until)
        _, anomalies = history.series(history.events)
        self.assertEqual([len(anomalies[key]) for key in ('sdk', 'feedback', 'deadline', 'gap')], [0, 1, 1, 0])

    def test_lost_packet_does_not_become_sdk_failure_or_false_pending_call(self):
        transport = Mock()
        prefix = 'realman_rl_simtoreal.monitoring.communication_monitor'
        with patch(prefix + '.socket.socket', return_value=transport):
            monitor = CommunicationPublisher('/tmp/fake-monitor.sock', ip='192.0.2.1', stage='move')
        history = _History()
        clock = Clock()
        with patch(prefix + '.monotonic', clock):
            operation = 'rm_movel'
            call_id = monitor.sdk_begin(operation, ([1., 2., 3.], 5))
            start = clock()
            clock.wait(.017)
            encode = monitor._encode

            def fail_one_result(event):
                if event['kind'] == 'sdk_end' and event['call_id'] == call_id:
                    raise TypeError('bad encoder')
                return encode(event)

            with patch.object(monitor, '_encode', side_effect=fail_one_result):
                monitor.sdk_end(call_id, operation, ([1., 2., 3.], 5), start, clock(), 0, None)
                read = 'rm_get_current_arm_state'
                read_id = monitor.sdk_begin(read, ())
                clock.wait(.007)
                monitor.sdk_end(read_id, read, (), clock() - .007, clock(), (-2, {}), None)
                monitor.close()
        history.ingest([json.loads(call.args[0]) for call in transport.sendto.call_args_list])
        self.assertEqual(history.calls[call_id]['outcome'], 'unobserved')
        self.assertEqual(history.calls[read_id]['outcome'], 'timeout')
        self.assertEqual(history.sequence_gaps, 1)
        self.assertEqual(history.latest['drops'], 1)
        _, anomalies = history.series(history.events)
        self.assertEqual([len(anomalies[key]) for key in ('sdk', 'feedback', 'deadline', 'gap')], [1, 0, 0, 1])

    def test_history_stays_bounded_and_late_events_do_not_restore_an_old_session(self):
        history = _History()

        def event(seq, *, session='first', started=1.):
            return dict(v=1, session=session, session_started_s=started, t=started + seq / 100,
                        seq=seq, drops=0, kind='sdk_end', operation='rm_get_gripper_state',
                        sdk_type='read', outcome='ok', started_s=started + seq / 100 - .001,
                        call_id=seq)

        total = history.events.maxlen + 20
        history.ingest(event(seq) for seq in range(1, total + 1))
        self.assertEqual((len(history.events), len(history.calls)), (history.events.maxlen, _HISTORY_CALLS))
        self.assertEqual(history.latest['seq'], total)
        history.ingest([event(1, session='second', started=10.), event(total + 1)])
        self.assertEqual(history.latest['session'], 'second')
        self.assertEqual(len(history.calls), 1)

    def test_encoding_stall_fills_only_the_bounded_publisher_queue(self):
        transport = Mock()
        prefix = 'realman_rl_simtoreal.monitoring.communication_monitor'
        with patch(prefix + '.socket.socket', return_value=transport):
            monitor = CommunicationPublisher('/tmp/fake-monitor.sock', ip='192.0.2.1', stage='move')
        entered, resume = Event(), Event()
        encode = monitor._encode

        def stalled(event):
            if event.get('name') == 'stall':
                entered.set()
                resume.wait(3)
            return encode(event)

        with patch.object(monitor, '_encode', side_effect=stalled):
            try:
                monitor.note('stall')
                self.assertTrue(entered.wait(2))
                for _ in range(_PUBLISH_QUEUE + 7):
                    monitor.note('next')
                self.assertEqual(len(monitor._queue), _PUBLISH_QUEUE)
            finally:
                resume.set()
                monitor.close()
        self.assertGreaterEqual(monitor.dropped, 7)

    def test_viewer_exit_crash_backlog_and_restart_leave_same_sdk_sequence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'monitor.sock'
            try:
                probe = _Receiver(path)
            except PermissionError as exc:
                self.skipTest(f'Linux Unix Socket binding denied by environment: {exc}')
            probe.close()
            publisher = CommunicationPublisher(path, ip='192.0.2.1', stage='survey')
            self.addCleanup(publisher.close)
            baseline = self._run_fake_session(None, lambda cycle: None)
            process = None
            dropped = None

            def change_viewer(cycle):
                nonlocal process, dropped
                if cycle == 1:
                    process = self._start_viewer(path, 'live')
                elif cycle == 3:
                    rows = self._finish_viewer(process)
                    self.assertTrue(any(row.get('operation') == 'rm_get_gripper_state' for row in rows), rows)
                    process = None
                elif cycle == 4:
                    process = self._start_viewer(path, 'live')
                elif cycle == 6:
                    process.kill()
                    process.communicate(timeout=5)
                    self.assertTrue(path.is_socket())
                    process = None
                elif cycle == 7:
                    process = self._start_viewer(path, 'backlog')
                    dropped = publisher.dropped
                elif cycle == 55:
                    self._finish_viewer(process)
                    self.assertGreater(publisher.dropped, dropped)
                    process = self._start_viewer(path, 'live')
                elif cycle == 57:
                    rows = self._finish_viewer(process)
                    self.assertTrue(any(row.get('operation') == 'rm_get_gripper_state'
                                        and row['drops'] >= dropped for row in rows), rows)
                    process = None

            try:
                self.assertEqual(self._run_fake_session(publisher, change_viewer), baseline)
            finally:
                if process is not None and process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)

    @staticmethod
    def _run_fake_session(monitor, change_viewer):
        client = Mock()
        client.handle = Mock(id=1)
        client.rm_create_robot_arm.return_value = client.handle
        client.rm_get_current_arm_state.return_value = 0, {'joint': [0.] * 6}
        client.rm_get_gripper_state.return_value = 0, {'actpos': 400}
        client.rm_delete_robot_arm.return_value = 0
        sdk = Mock()
        sdk.RoboticArm.return_value = client
        connection = RealManConnection('192.0.2.1', 8080, 80, monitor=monitor)
        with patch('realman_rl_simtoreal.hardware.sdk._load_sdk', return_value=sdk):
            connection.open()
            try:
                for cycle in range(58):
                    change_viewer(cycle)
                    assert connection.read('rm_get_current_arm_state')['joint'] == [0.] * 6
                    assert connection.read('rm_get_gripper_state')['actpos'] == 400
            finally:
                connection.close()
        return client.mock_calls

    @staticmethod
    def _start_viewer(path, mode):
        script = """
import json, sys
from time import sleep
from realman_rl_simtoreal.monitoring.communication_monitor import _Receiver
receiver = _Receiver(sys.argv[1])
try:
    if sys.argv[2] == 'live':
        receiver.start()
    print('ready', flush=True)
    sys.stdin.readline()
    if sys.argv[2] == 'live':
        sleep(.04)
    print(json.dumps(receiver.drain()))
finally:
    receiver.close()
"""
        process = subprocess.Popen([sys.executable, '-IBu', '-c', script, str(path), mode],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if select([process.stdout], [], [], 5)[0] and process.stdout.readline().strip() == 'ready':
            return process
        process.kill()
        _, error = process.communicate(timeout=5)
        raise AssertionError(f'Viewer child did not bind: {error}')

    def _finish_viewer(self, process):
        output, error = process.communicate('\n', timeout=5)
        self.assertEqual(process.returncode, 0, error)
        return json.loads(output)


if __name__ == "__main__":
    unittest.main()
