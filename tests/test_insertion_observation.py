"""部分可观测插入。首帧拒检、遮挡、物理复拍和历史回归。"""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from realman_rl_simtoreal.tasks.insertion.config import InsertionConfig
from realman_rl_simtoreal.tasks.insertion.env import InsertionEnv
from realman_rl_simtoreal.tasks.insertion.observation import SlotEstimate
from realman_rl_simtoreal.tasks.insertion.policy_io import FRAME_SIZE, SCALE


class ObservationTests(unittest.TestCase):
    def environment(self, **kwargs):
        env = InsertionEnv(5, config=InsertionConfig(uncertainty=4, **kwargs))
        self.addCleanup(env.close)
        return env

    def test_initial_only_is_one_frame_and_no_hidden_refresh(self):
        e = self.environment(history_steps=8)
        camera = e.robot.camera
        with patch.object(camera, 'capture', wraps=camera.capture) as capture:
            obs, _ = e.reset(seed=122)
            self.assertEqual(obs.shape, (57+8*FRAME_SIZE,))
            self.assertFalse(obs[57:-FRAME_SIZE].any())
            self.assertFalse(e.estimate.visible.any())
            self.assertTrue((e.estimate.last_seen < e.robot.data.time).all())
            initial = e.estimate.initial.copy()
            before = e.sensors
            action = np.linspace(-.2, .2, 6)
            obs, *_ = e.step(action)
            row = obs[-FRAME_SIZE:]
            np.testing.assert_allclose(row[10:16], action)
            np.testing.assert_allclose(row[16:22], e.accepted/SCALE, atol=1e-6)
            np.testing.assert_allclose(row[22:25], (e.sensors.tcp-before.tcp)/SCALE[:3], atol=1e-6)
            np.testing.assert_allclose(row[:6], obs[15:21])
            self.assertEqual(row[-1], 1.)
            for _ in range(40):
                e.step(np.zeros(6))
            self.assertEqual(capture.call_count, 1)
            np.testing.assert_array_equal(initial, e.estimate.initial)
            self.assertGreater(np.linalg.norm(initial-e.estimate.centers), .0001)
            reset, _ = e.reset(seed=122)
            self.assertFalse(reset[57:-FRAME_SIZE].any())
            self.assertEqual(capture.call_count, 2)

    def test_occlusion_and_missing_initial_detection(self):
        e = self.environment()
        e.reset(seed=108)
        camera = e.robot.camera
        initial = camera.frame
        estimate = e.estimate
        seen = estimate.last_seen.copy()
        previous = estimate.centers.copy()
        blank = replace(initial, rgb=np.zeros_like(initial.rgb))
        with self.assertRaisesRegex(ValueError, 'Both side blocks'):
            SlotEstimate(blank, camera.base_pose())
        estimate.observe(blank, camera.base_pose())
        self.assertFalse(estimate.visible.any())
        np.testing.assert_array_equal(estimate.centers, previous)
        # 原插入起点的实际视角自然挡住左块，仍可更新右块。
        estimate.observe(camera.capture(), camera.base_pose())
        np.testing.assert_array_equal(estimate.visible, [False, True])
        np.testing.assert_array_equal(estimate.centers[0], previous[0])
        self.assertEqual(estimate.last_seen[0], seen[0])
        self.assertGreater(estimate.last_seen[1], seen[1])

    def test_reobservation_moves_within_budget(self):
        e = self.environment(observation_mode='wrist_hsv')
        e.reset(seed=105)
        # 注入可观测的受阻计数，验证复拍沿物理轨迹执行，不能瞬移或暂停计时。
        e.history.guide.blocked_steps = 5
        t = e.robot.data.time
        states = set()
        for _ in range(e.config.max_steps):
            _, _, done, timeout, _ = e.step(np.zeros(6))
            states.add(e.history.look)
            if done or timeout or (e.history.reobserved and e.history.look is None):
                break
        self.assertEqual(states, {'lift', 'capture', 'return', None})
        self.assertTrue(e.history.reobserved)
        self.assertGreater(e.estimate.last_seen.min(), t)
        self.assertAlmostEqual(e.robot.data.time-t, e.steps*e.config.control_period)
        self.assertLess(e.steps, e.config.max_steps)
        self.assertEqual(e.estimate.captures, 1+e.steps//4)

    def test_invalid_settings(self):
        for setting in (dict(observation_mode='truth'), dict(history_steps=1)):
            with self.assertRaises(ValueError):
                InsertionConfig(**setting)
