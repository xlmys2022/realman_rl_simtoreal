"""对部署检查点交叉验证影子编解码、策略动作和 50 ms 时钟。"""

from dataclasses import replace
import os
import unittest

import numpy as np

os.environ.setdefault('MUJOCO_GL', 'egl')

from realman_rl_simtoreal.deployment.ppo_shadow import DEFAULT_PPO_CHECKPOINT, RealPPOShadow
from realman_rl_simtoreal.envs.factory import make_tabletop_cartesian_env
from realman_rl_simtoreal.rl.ppo_cartesian import deterministic_action
from realman_rl_simtoreal.tasks.grasp.tabletop_policy_io import VisualPolicyProprioception


@unittest.skipUnless(DEFAULT_PPO_CHECKPOINT.is_file(), '需要本机实测迁移检查点')
class DeployableCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shadow = RealPPOShadow(DEFAULT_PPO_CHECKPOINT, cycle_tolerance_s=.001)
        cfg = replace(cls.shadow.config, cache_startup=True)
        cls.env = make_tabletop_cartesian_env(cfg)
        cls.addClassCleanup(cls.env.close)

    def setUp(self):
        self.obs, _ = self.env.reset(seed=707612)
        self.shadow.reset()

    def sample(self):
        robot = self.env.robot
        origin, rotation = self.env.camera.base_pose()
        gripper = robot.get_gripper_state()
        return VisualPolicyProprioception(
            robot.data.time, rotation.T @ (robot.tcp_pose()[0] - origin), rotation.T @ robot.tcp_velocity(),
            gripper['width_m'], gripper['velocity_m_s'], self.env._jaw_reference,
            rotation.T @ (self.env.controller.reference - origin), self.env.controller.last_fraction,
        )

    def start(self, sample=None):
        return self.shadow.start(self.env.camera.frame, self.sample() if sample is None else sample,
                                 tcp_rotation_base=self.env.robot.tcp_pose()[1])

    def test_actual_checkpoint_matches_simulation_at_every_cycle(self):
        decision = self.start()
        for cycle in range(20):
            self.assertFalse(decision['motion_sent'])
            self.assertEqual(decision['cycle'], cycle)
            np.testing.assert_array_equal(decision['policy_observation'], self.obs)
            np.testing.assert_array_equal(decision['raw_action'], deterministic_action(self.shadow.model, self.obs))
            before = self.env.controller.reference.copy()
            self.obs, _, done, timeout, info = self.env.step(np.asarray(decision['action'], dtype=np.float32))
            self.assertFalse(done or timeout)
            np.testing.assert_allclose(np.asarray(info['requested_tcp_m']) - before,
                                       decision['tcp_delta_base_m'], atol=1e-12)
            base = self.env.robot.base_position
            accepted = before + info['ik_fraction'] * (decision['sim_envelope_ik_candidate_base_m'] + base - before)
            np.testing.assert_allclose(info['commanded_tcp_m'], accepted, atol=1e-12)
            self.assertEqual(info['jaw_command_reference_m'], decision['jaw_target_m'])
            decision = self.shadow.step(self.sample())
        self.assertFalse(self.shadow.interface.observer.needs_camera)

    def test_missed_cycle_requires_a_new_episode(self):
        sample = self.sample()
        self.start(sample)
        with self.assertRaisesRegex(ValueError, '固定时钟'):
            self.shadow.step(replace(sample, timestamp_s=sample.timestamp_s+.10))
        with self.assertRaisesRegex(ValueError, '已结束'):
            self.shadow.step(replace(sample, timestamp_s=sample.timestamp_s+.05))

    def test_start_requires_paired_frame_and_si_telemetry(self):
        with self.assertRaisesRegex(ValueError, 'RGB-D'):
            self.shadow.step(self.sample())
        self.shadow.reset()
        raw = replace(self.sample(), gripper_width_m=1001.)
        with self.assertRaisesRegex(ValueError, 'range in metres'):
            self.start(raw)

    def test_start_checks_the_trained_observation_pose(self):
        sample = self.sample()
        moved = replace(sample, tcp_base_m=sample.tcp_base_m + [.002, 0., 0.])
        with self.assertRaisesRegex(ValueError, '训练观察位'):
            self.start(moved)

    def test_start_requires_measured_fixed_wrist_orientation(self):
        with self.assertRaisesRegex(ValueError, '起始腕姿'):
            self.shadow.start(self.env.camera.frame, self.sample(), tcp_rotation_base=np.eye(3))


if __name__ == '__main__':
    unittest.main()
