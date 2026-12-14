"""离线覆盖 PPO 真机遥测的 50 ms 调度、超时和不健康回包。"""

import json
import unittest

import numpy as np

from realman_rl_simtoreal.common.monitoring.communication import collect_communication_telemetry
from realman_rl_simtoreal.hardware import HardwareTimeout
from realman_rl_simtoreal.robot.model.state import ArmState, GripperState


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


if __name__ == "__main__":
    unittest.main()
