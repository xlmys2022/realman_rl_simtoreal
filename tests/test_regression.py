"""正式权重、实测工位和训练闭环的离线回归。"""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from realman_rl_simtoreal import MODELS, ROOT
from realman_rl_simtoreal.control import CartesianFeedback
from realman_rl_simtoreal.deployment import DEFAULT_PPO_CHECKPOINT, RealPPOShadow
from realman_rl_simtoreal.lift import LiftEnv
from realman_rl_simtoreal.policy import deterministic_action, load_model, make_env


class Regression(unittest.TestCase):
    def test_reach_sequence(self):
        model, cfg = load_model(MODELS / 'reach/model.zip', 'reach')
        env = make_env('reach', cfg['environment'])
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=191001)
        np.testing.assert_allclose(deterministic_action(model, obs), [3.3674083, -2.3461483, -2.054653], atol=1e-6)
        total = 0.0
        for i in range(1186):
            obs, reward, done, timeout, info = env.step(model.predict(obs, deterministic=True)[0])
            total += reward
            if done or timeout:
                break
        self.assertEqual((i + 1, info['goals_completed'], info['termination_reason']), (1186, 5, 'success'))
        self.assertAlmostEqual(total, 187.5509387872, places=4)

    def test_insertion_force_history(self):
        model, cfg = load_model(MODELS / 'insertion/model.zip', 'insertion')
        env = make_env('insertion', cfg['environment'])
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=108)
        total = 0.0
        for i in range(110):
            obs, reward, done, timeout, info = env.step(model.predict(obs, deterministic=True)[0])
            total += reward
            if done or timeout:
                break
        self.assertEqual((i + 1, info['termination_reason']), (110, 'success'))
        self.assertAlmostEqual(total, 20.7981723061, places=4)
        self.assertGreaterEqual(info['hold_s'], 0.5)

    def test_lift_shadow_and_contact(self):
        shadow = RealPPOShadow(DEFAULT_PPO_CHECKPOINT, cycle_tolerance_s=0.001)
        env = LiftEnv(shadow.config)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=707600)
        origin, rotation = env.camera.base_pose()
        robot = env.robot
        total = 0.0
        for i in range(998):
            action = deterministic_action(shadow.model, obs)
            if i < 20:
                jaw = robot.get_gripper_state()
                sample = CartesianFeedback(
                    robot.data.time,
                    rotation.T @ (robot.tcp_pose()[0] - origin),
                    rotation.T @ robot.tcp_velocity(),
                    jaw['width_m'],
                    jaw['velocity_m_s'],
                    env._jaw_reference,
                    rotation.T @ (env.controller.reference - origin),
                    env.controller.last_fraction,
                )
                decision = (
                    shadow.step(sample)
                    if i
                    else shadow.start(env.camera.frame, sample, tcp_rotation_base=robot.tcp_pose()[1])
                )
                np.testing.assert_array_equal(decision['policy_observation'], obs)
                np.testing.assert_array_equal(decision['raw_action'], action)
                before = env.controller.reference.copy()
            obs, reward, done, timeout, info = env.step(np.clip(action, -1, 1))
            if i < 20:
                np.testing.assert_allclose(
                    np.asarray(info['requested_tcp_m']) - before, decision['tcp_delta_base_m'], atol=1e-12
                )
                self.assertEqual(env._jaw_reference, decision['jaw_target_m'])
            total += reward
            if done or timeout:
                break
        self.assertEqual((i + 1, info['termination_reason']), (998, 'success'))
        self.assertTrue(info['physical_audit_success'])
        self.assertAlmostEqual(total, 122.4040640444, places=4)
        with self.assertRaisesRegex(ValueError, '固定时钟'):
            shadow.step(sample)

    def test_offline_site_and_zero_path(self):
        result = subprocess.check_output(
            [sys.executable, str(ROOT / 'scripts/deploy.py'), '--validate-site', '--from-zero'], text=True
        )
        self.assertIn('"motion_enabled": false', result)

    def test_train_save_reload(self):
        with TemporaryDirectory() as temp:
            for task in ('reach', 'lift', 'insertion'):
                with self.subTest(task=task):
                    path = Path(temp) / task
                    subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / 'scripts/train.py'),
                            task,
                            '--run-dir',
                            str(path),
                            '--steps',
                            '4',
                            '--n-envs',
                            '1',
                            '--n-steps',
                            '4',
                            '--batch-size',
                            '4',
                        ],
                        check=True,
                        capture_output=True,
                    )
                    model, cfg = load_model(path / 'final/model.zip', task)
                    self.assertEqual(model.num_timesteps, 4)
                    self.assertEqual(cfg['task'], task)
                    self.assertEqual(len((path / 'train.csv').read_text().splitlines()), 2)
