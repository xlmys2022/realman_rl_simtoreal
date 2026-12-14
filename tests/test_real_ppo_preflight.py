"""单帧 PPO 现场预检。用替身设备覆盖门限与只读边界。"""

from contextlib import redirect_stderr
import io
from runpy import run_path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from realman_rl_simtoreal.robot.perception.calibration import load_calibration
from realman_rl_simtoreal.apps.deployment.grasp_config import grasp_site, read_site
from dataclasses import replace

from realman_rl_simtoreal.apps.deployment.grasp_config import combined_ppo_site
from realman_rl_simtoreal.hardware.cartesian_servo import PlanarWorkspace
from realman_rl_simtoreal.apps.deployment.ppo_preflight import (
    assess_policy_waypoints, collect_ppo_preflight, validate_ppo_site,
)
from realman_rl_simtoreal.robot.perception.localization import StationaryCube
from realman_rl_simtoreal.hardware import HardwareError
from realman_rl_simtoreal.robot.model.state import GripperState
from realman_rl_simtoreal.hardware.gripper import RealManGripper
from realman_rl_simtoreal.robot.model.realman_config import REALMAN_TABLETOP
from realman_rl_simtoreal.common.paths import PROJECT_ROOT
from realman_rl_simtoreal.robot.model.observation_poses import REALMAN_TRANSFER_OBSERVATION
from realman_rl_simtoreal.tasks.grasp.config import CartesianTabletopConfig


class PPOPreflightTests(unittest.TestCase):
    def setUp(self):
        self.calibration = load_calibration()
        self.site = grasp_site(read_site(PROJECT_ROOT / "configs/realman/workcell"
                                        / "grasp_site.onsite_pregrasp_20261127.json"),
                               self.calibration, until="open")
        config = CartesianTabletopConfig(scene_profile="realman_transfer", vision_initial_only=True,
                                        vision_estimator="near_faces", object_radius=.02)
        trained = REALMAN_TRANSFER_OBSERVATION
        self.policy = SimpleNamespace(config=config, start_tcp_base_m=np.array(trained.tcp_m)-[0., 0., .79],
                                      start_rotation_base=np.array(trained.tool_rotation),
                                      checkpoint="verified_checkpoint", checkpoint_sha256="verified_hash")
        self.arm = Mock(identity={"model": "RML63II-6FB"})
        self.frames = {"work": {"name": "Base", "pose": [0.] * 6},
                       "tool": {"name": "Grip_plus", "pose": [0., 0., .256, 0., 0., 0.]}}
        self.arm.read_frames.return_value = self.frames
        self.arm.read_collision_stage.return_value = 4
        self.tcp = np.eye(4)
        self.tcp[:3, 3] = self.policy.start_tcp_base_m
        self.tcp[:3, :3] = self.policy.start_rotation_base
        flange = self.tcp @ np.linalg.inv(self.calibration.T_flange_tcp)
        self.arm.check_motion_ready.return_value = SimpleNamespace(T_base_flange=flange)
        self.gripper = Mock()
        self.gripper.read_state.return_value = GripperState(True, True, 1001, 0, 28, 1, 0, 1.)
        self.gripper.verify_ready.side_effect = RealManGripper.verify_ready
        self.camera = Mock(intrinsics=REALMAN_TABLETOP.camera_intrinsics)
        self.center = np.r_[config.object_xy, -.03]
        self.localizer = Mock()
        self.localizer.estimate_stationary.return_value = StationaryCube(
            self.center, (0.,) * 8, self.tcp, 8, 8, .0005)
        self.tracker = Mock()
        self.tracker.state.return_value = dict(visible=True, expired=False, position_m=self.center)

    def collect(self):
        warm_up = Mock()
        with (patch("realman_rl_simtoreal.apps.deployment.ppo_preflight.RealCubeLocalizer", return_value=self.localizer),
              patch("realman_rl_simtoreal.apps.deployment.ppo_preflight.make_visual_tracker",
                    return_value=self.tracker) as tracker):
            report = collect_ppo_preflight(self.policy, self.site, self.calibration, self.arm,
                                           self.gripper, self.camera, warm_up=warm_up)
            tracker.assert_called_once_with(self.policy.config)
        warm_up.assert_called_once_with(self.camera)
        return report

    def test_site_and_vision_pass_without_policy_or_motion(self):
        validate_ppo_site(self.policy, self.site, self.calibration)
        report = self.collect()
        self.assertTrue(report["observation_pose_accepted"] and report["final_frame_accepted"])
        self.assertFalse(report["ready_for_live_motion"] or report["motion_sent"])
        self.assertEqual(report["gripper_raw"]["opening_raw"], 1001)
        self.assertNotIn("policy_observation", report)
        self.assertEqual({call[0] for call in self.arm.method_calls},
                         {"read_frames", "check_motion_ready", "read_collision_stage"})
        self.assertEqual({call[0] for call in self.gripper.method_calls}, {"read_state", "verify_ready"})

    def test_stale_frame_and_wrong_pose_are_independent(self):
        self.tracker.state.return_value["expired"] = True
        self.assertFalse(self.collect()["final_frame_accepted"])
        self.tracker.state.return_value["expired"] = False
        self.policy.start_tcp_base_m += [.002, 0., 0.]
        report = self.collect()
        self.assertFalse(report["observation_pose_accepted"])
        self.assertTrue(report["final_frame_accepted"])

    def test_wrong_active_tool_stops_before_camera_capture(self):
        self.frames["tool"]["name"] = "Arm_Tip"
        with self.assertRaisesRegex(HardwareError, "Grip_plus"):
            collect_ppo_preflight(self.policy, self.site, self.calibration, self.arm,
                                  self.gripper, self.camera, warm_up=Mock())
        self.arm.check_motion_ready.assert_not_called()

    def test_waypoints_report_real_low_workcell_limits_in_base_millimetres(self):
        grasp = grasp_site(read_site(PROJECT_ROOT / "configs/realman/workcell"
                                     / "grasp_site.onsite_grasp_lift_20261127.json"), self.calibration)
        regions = (self.site.motion, grasp.motion)
        targets, rejected = assess_policy_waypoints(grasp, regions, (.32851528, -.02756966, -.02834547),
                                                    lift_height_m=.030)
        np.testing.assert_allclose(targets["pregrasp_tcp_base_m"], [.32851528, -.02756966, -.00605])
        np.testing.assert_allclose(targets["grasp_tcp_base_m"], [.32851528, -.02756966, -.02605])
        self.assertTrue(any("夹持位" in item and "Y [-23.80, -19.65]" in item for item in rejected))
        # A centre may fit the high approach area while missing the narrow low grasp area.
        _, rejected = assess_policy_waypoints(grasp, regions, (.329, -.024, -.030), lift_height_m=.030)
        self.assertEqual(len(rejected), 1)
        self.assertIn("夹持位", rejected[0])
        _, rejected = assess_policy_waypoints(grasp, regions, (.329, -.0217, -.030), lift_height_m=.030)
        self.assertEqual(rejected, [])

    def test_ppo_workspace_admits_the_real_handoff_and_bounds_the_disk(self):
        low = grasp_site(read_site(PROJECT_ROOT / "configs/realman/workcell"
                                   / "grasp_site.onsite_grasp_lift_20261127.json"), self.calibration)
        merged = combined_ppo_site(low, self.site)
        disk = PlanarWorkspace(tuple(self.policy.config.object_xy), .020)
        site = replace(merged, motion=disk.enclose(merged.motion))
        for key in ("workspace_min_m", "workspace_max_m"):
            self.assertEqual(getattr(site.motion, key)[2], getattr(merged.motion, key)[2])
        self.assertEqual(site.motion.max_linear_speed_m_s, merged.motion.max_linear_speed_m_s)
        measured = (.325227, -.021702, -.028020)
        _, rejected = assess_policy_waypoints(site, (site.motion,), measured, lift_height_m=.030)
        self.assertTrue(disk.contains(measured))
        self.assertEqual(rejected, [])
        diagonal_edge = np.r_[np.asarray(disk.center_m) + .02, -.006]
        self.assertFalse(disk.contains(diagonal_edge))
        bounded = disk.bound_target(diagonal_edge)
        self.assertTrue(disk.contains(bounded))
        self.assertEqual(bounded[2], diagonal_edge[2])

    def test_execute_requires_measured_gripper_calibration(self):
        main = run_path(str(PROJECT_ROOT / "scripts/deploy/grasp_real_cube.py"))["main"]
        with patch.dict(main.__globals__, {"RealManArm": Mock()}) as namespace, redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as result:
                main(["ppo", "--site", "not-a-real-file", "--execute"])
            self.assertEqual(result.exception.code, 2)
            self.assertIn("--gripper-calibration", stderr.getvalue())
            namespace["RealManArm"].assert_not_called()


if __name__ == "__main__":
    unittest.main()
