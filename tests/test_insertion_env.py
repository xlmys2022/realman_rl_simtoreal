"""三物块真实接触、复位可重现性和 Gym 接口检查。"""
import unittest
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from realman_rl_simtoreal.tasks.insertion.env import InsertionEnv
from realman_rl_simtoreal.tasks.insertion.config import InsertionConfig
from realman_rl_simtoreal.tasks.insertion.geometry import physical_status


class SimulationTests(unittest.TestCase):
    def test_gym_reset_and_observation(self):
        env = InsertionEnv(level=5, cache=True)
        self.addCleanup(env.close)
        check_env(env, skip_render_check=True)
        first, _ = env.reset(seed=27)
        fresh = InsertionEnv(level=5)
        self.addCleanup(fresh.close)
        other, _ = fresh.reset(seed=27)
        np.testing.assert_allclose(first, other, atol=1e-6)
        self.assertEqual(first.shape, (537,))
        # 改变仿真特权的插入块真值，显式传感器编码不应发生变化。
        env.robot.data.qpos[12] += .003
        fresh_sensors = env.read_sensors()
        fresh_sensors.base = env.sensors.base
        np.testing.assert_array_equal(first[:36], fresh_sensors.encode(np.zeros(6)))
        with self.assertRaises(ValueError):
            env.step(np.zeros(4))
        with self.assertRaises(ValueError):
            env.step(np.full(6, np.nan))

    def test_free_bodies_and_stable_grip(self):
        env = InsertionEnv(level=0)
        self.addCleanup(env.close)
        _, info = env.reset(seed=18)
        r = env.robot
        self.assertAlmostEqual(info['gap'], .025, delta=.0006)
        self.assertEqual(sum(r.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE), 3)
        self.assertTrue(np.all(r.model.eq_type == mujoco.mjtEq.mjEQ_JOINT))
        for j, mass in zip(r.objects, (.05824, .06656, .06656)):
            self.assertAlmostEqual(r.model.body_mass[j.bodyid[0]], mass)
            self.assertEqual(r.model.body_gravcomp[j.bodyid[0]], 0.)
        np.testing.assert_allclose(r.model.geom('target_box').size, [.01, .02, .035])
        self.assertAlmostEqual(r.gripper.get_width(), .04, delta=.0001)
        self.assertTrue(np.all(r.policy.grip(r.model, r.data) > .1))
        self.assertEqual(r.data.sensordata.shape, (6,))
        self.assertFalse(r.data.xfrc_applied.any())
        self.assertFalse(r.data.qfrc_applied.any())

    def test_narrow_contact_and_hold(self):
        env = InsertionEnv(level=5)
        self.addCleanup(env.close)
        _, start = env.reset(seed=5)
        self.assertLess(start['gap'], .02)
        touched = False
        for _ in range(env.config.max_steps):
            obs, _, done, timeout, info = env.step(np.zeros(6))
            self.assertTrue(env.observation_space.contains(obs))
            r = env.robot
            margin, _, depth = physical_status(r.poses, r.velocities, r.gripped)
            self.assertGreaterEqual(margin.min(), 0.)
            self.assertFalse({'pushed', 'margin_m', 'depth_m'} & info.keys())
            touched |= r.pushed
            if done or timeout:
                break
        self.assertTrue(touched)
        self.assertTrue(info['is_success'])
        self.assertGreaterEqual(depth, .038)
        self.assertGreaterEqual(env.held, env.hold_ticks)
        self.assertGreater(env.sensors.gap, start['gap'])
        self.assertGreaterEqual(min(env.robot.policy.grip(env.robot.model, env.robot.data)), .1)

    def test_free_boundary_and_time_limit(self):
        env = InsertionEnv(level=0, config=InsertionConfig(max_steps=1))
        self.addCleanup(env.close)
        env.reset(seed=0)
        _, _, done, timeout, _ = env.step(np.zeros(6))
        self.assertFalse(done)
        self.assertTrue(timeout)
        env.reset(seed=0)
        # 物理初始状态平移至边界外，无墙壁碰撞，环境必须判失败。
        env.robot.data.qpos[20] = .006
        _, _, done, timeout, info = env.step(np.zeros(6))
        self.assertTrue(done)
        self.assertFalse(timeout)
        self.assertEqual(info['termination_reason'], 'out_of_bounds')


if __name__ == '__main__':
    unittest.main()
