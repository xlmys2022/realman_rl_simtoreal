"""离线检查 EG2-4C2 实测开口和位置指令区间。"""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from realman_rl_simtoreal.deployment.calibration import CalibrationError
from realman_rl_simtoreal.deployment.gripper_calibration import load_gripper_calibration
from realman_rl_simtoreal.tasks.grasp.tabletop_policy_io import JAW_WIDTH_SCALE_M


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
        self.assertAlmostEqual(calibration.gap_from_feedback(512, "closing"),
                               0.020 + (512 - 245) / (903 - 245) * 0.045)

    def test_asymmetric_command_and_feedback_axes_are_independent(self):
        calibration = self.load()
        self.assertEqual(calibration.command_for_gap(0.020, "opening"), 230)
        self.assertEqual(calibration.command_for_gap(0.020, "closing"), 219)
        self.assertNotEqual(calibration.gap_from_feedback(245, "opening"),
                            calibration.gap_from_feedback(245, "closing"))
        self.assertNotEqual(calibration.gap_from_command(230, "opening"),
                            calibration.gap_from_feedback(230, "opening"))
        command = calibration.command_for_gap(0.041, "closing")
        self.assertIs(type(command), int)
        self.assertAlmostEqual(calibration.gap_from_command(command, "closing"), 0.041, delta=0.00005)

    def test_feedback_can_be_calibrated_before_command_axis(self):
        for row in self.data["samples"]["closing"]:
            row.pop("command_raw", None)
        calibration = self.load()
        calibration.require_coverage(0.002, JAW_WIDTH_SCALE_M - 0.002)
        self.assertFalse(calibration.has_command_mapping)
        self.assertEqual(calibration.gap_from_feedback(245, "closing"), 0.020)
        for callback in (lambda: calibration.command_for_gap(0.020, "closing"),
                         lambda: calibration.require_coverage(0.002, 0.064, require_commands=True)):
            with self.assertRaisesRegex(CalibrationError, "closing.*缺少"):
                callback()

    def test_missing_direction_or_provenance_is_rejected(self):
        del self.data["samples"]["closing"]
        with self.assertRaisesRegex(CalibrationError, "closing"):
            self.load()
        self.data["source"]["type"] = "simulation"
        with self.assertRaisesRegex(CalibrationError, "field_measurement"):
            self.load()

    def test_rejects_nonphysical_samples_and_raw_unit_mixups(self):
        sample = self.data["samples"]["opening"][0]
        valid = copy.deepcopy(sample)
        cases = (("gap_m", 71), ("gap_m", -0.002), ("gap_m", float("nan")),
                 ("feedback_raw", 0.002), ("feedback_raw", True), ("command_raw", 1001),
                 ("command_raw", -2))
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
        for callback in (lambda: calibration.gap_from_feedback(1002, "opening"),
                         lambda: calibration.command_for_gap(0.066, "closing"),
                         lambda: calibration.gap_from_command(931, "opening")):
            with self.assertRaisesRegex(CalibrationError, "超出实测覆盖范围"):
                callback()
        with self.assertRaisesRegex(CalibrationError, "方向"):
            calibration.gap_from_feedback(245, "unknown")


if __name__ == "__main__":
    unittest.main()
