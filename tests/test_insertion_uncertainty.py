"""固定 S5 下的支承、可观测性和动作权限回归。"""
from copy import deepcopy
from itertools import product
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from realman_rl_simtoreal.tasks.insertion.config import InsertionConfig, TABLE, TIP_OFFSET
from realman_rl_simtoreal.tasks.insertion.env import InsertionEnv
from realman_rl_simtoreal.tasks.insertion.policy_io import ContactHistory, ACTION_SCALE, decode
from realman_rl_simtoreal.tasks.insertion.uncertainty import Conditions
from realman_rl_simtoreal.tasks.insertion.geometry import physical_status


class UncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.env = InsertionEnv(5, config=InsertionConfig(uncertainty=4))
        self.addCleanup(self.env.close)

    def test_replay_and_history(self):
        e = self.env
        check_env(e, skip_render_check=True)
        obs, _ = e.reset(seed=108)
        self.assertEqual(obs.shape, (537,))
        initial = e.initial.copy()
        hidden = e.conditions
        obs2, *_ = e.step(np.zeros(6))
        np.testing.assert_array_equal(obs2[-60:-54], obs[15:21])
        e.set_difficulty(1)
        self.assertEqual(e.difficulty, 4)
        e.reset(seed=108)
        np.testing.assert_array_equal(e.initial, initial)
        self.assertEqual(e.conditions.masses, hidden.masses)
        self.assertEqual(e.conditions.rail_delta, (0., 0.))
        self.assertEqual(e.conditions.grip_x_z_pitch, (0., 0., 0.))
        e.set_difficulty(4)
        np.testing.assert_allclose(e.reset(seed=108)[0], obs, atol=1e-6)
        self.assertEqual(e.conditions, hidden)

    def test_mass_inertia_and_effective_contacts(self):
        e = self.env
        e.reset(seed=144)
        r, c = e.robot, e.conditions
        floor = {}
        for contact in r.data.contact:
            names = {r.model.geom(i).name for i in contact.geom}
            if 'support_top' in names:
                floor[(names-{'support_top'}).pop()] = contact.friction[:2].copy()
        # 不允许原来的整块碰撞与支承带重复承载。
        self.assertEqual(len(floor), 4)
        for i, side in enumerate(('left', 'right')):
            body = r.model.body(side+'_object')
            self.assertAlmostEqual(body.mass[0], c.masses[i])
            self.assertAlmostEqual(r.nominal.body(body.name).mass[0], .06656)
            inertia = (1040*(.04**5-.03**5)+(c.masses[i]-.03848)*.03**2)/6
            np.testing.assert_allclose(body.inertia, inertia, atol=1e-12)
            for j, sign in enumerate((-1, 1)):
                mu = c.floor_mu[i]+sign*c.rail_delta[i]
                self.assertTrue(.1 <= mu <= .74)
                np.testing.assert_allclose(floor[f'{side}_rail_{j}'], mu)
            pairs = [k for k, pair in enumerate(zip(r.model.pair_geom1, r.model.pair_geom2))
                     if {r.model.geom(g).name for g in pair} == {'target_box', side+'_box'}]
            self.assertEqual(len(pairs), 1)
            np.testing.assert_allclose(r.model.pair_friction[pairs[0], :2], c.peg_mu[i])

    def test_no_truth_in_control_or_candidate_filter(self):
        e = self.env
        obs, _ = e.reset(seed=122)
        r = e.robot
        measured = deepcopy(e.sensors)
        def candidate():
            # 只求参考，阻止真正执行。两次从同样的关节命令与 TCP 参考开始。
            reference, orientation = e.servo.reference.copy(), e.servo.orientation.copy()
            with patch.object(r, 'advance') as execute:
                result = e.servo.execute([.0004, 0., -.001], r.width, delta_rotation=np.zeros(3))
            e.servo.reference, e.servo.orientation = reference, orientation
            return execute.call_args.args[0].copy(), result['ik_fraction']

        target, fraction = candidate()
        self.assertGreater(fraction, 0.)
        # 真值下构造夹指碰撞并修改质量、摩擦、夹持姿态。冻结上一帧的实际可用观测。
        r.data.qpos[19:22] = [.35, .02, .842]
        r.data.qpos[12] += .002
        r.model.pair_friction[:, :2] = .2
        r.model.body_mass[e.side_ids] = .09
        mujoco.mj_forward(r.model, r.data)
        self.assertTrue((r.policy.types(r.data) == 0).any())
        self.assertEqual(r.reference_is_safe(r.get_joint_state()['reference_rad']), (True, None))
        np.testing.assert_array_equal(r._probe.qpos[19:22], measured.centers[0])
        sensors = e.read_sensors()
        np.testing.assert_array_equal(sensors.centers, measured.centers)
        np.testing.assert_array_equal(sensors.rotations, measured.rotations)
        rebuilt = ContactHistory(sensors, e.config.history_steps).observe(
            sensors, np.zeros(6), e.estimate, r.data.time, e.accepted, e.servo.last_fraction)
        np.testing.assert_array_equal(rebuilt, obs)
        changed, changed_fraction = candidate()
        np.testing.assert_allclose(changed, target, atol=1e-12, rtol=0)
        self.assertEqual(changed_fraction, fraction)
        # 只有测量也发生变化时，预检才应拒绝参考。真实接触仍由推进后的监督终止。
        measured.centers[0] = r.data.qpos[19:22]
        r.update_probe(measured, TIP_OFFSET-.035)
        self.assertEqual(r.reference_is_safe(r.get_joint_state()['reference_rad']), (False, 'robot_collision'))
        r.integrate(r.get_joint_state()['reference_rad'], 1)
        self.assertIsNotNone(r.failure)

    def test_guide_can_finish_sticky_contact_and_near_edge_without_rl(self):
        for seed in (108, 122, 144, 130238, 120110):
            self.env.reset(seed=seed)
            with self.subTest(seed=seed):
                for _ in range(self.env.config.max_steps):
                    obs, _, done, timeout, info = self.env.step(np.zeros(6))
                    self.assertTrue(self.env.observation_space.contains(obs))
                    if done or timeout:
                        break
                self.assertEqual(info['termination_reason'], 'success')
                self.assertGreaterEqual(self.env.held, self.env.hold_ticks)

    def test_unobserved_grip_and_full_residual_authority(self):
        e = self.env
        e.set_level(0)
        self.assertLessEqual(e.config.workspace_low[2], TABLE+TIP_OFFSET-.001)
        e.reset(seed=8)
        s = e.sensors
        s.tip[2] = .0001
        for sign in (-1, 1):
            full = decode(np.full(6, sign), s)
            self.assertAlmostEqual(full[2], sign*ACTION_SCALE[2])
            self.assertAlmostEqual(full[5], sign*ACTION_SCALE[4])
        for signs in product((-1, 1), repeat=3):
            grip = tuple(np.array(signs)*[.00045, .00075, np.deg2rad(.65)])
            with self.subTest(grip=grip), patch('realman_rl_simtoreal.tasks.insertion.env.sample_conditions',
                                                return_value=Conditions(grip_x_z_pitch=grip)):
                e.reset(seed=8)
                self.assertAlmostEqual(np.linalg.norm(e.sensors.offset), TIP_OFFSET)
                for _ in range(e.config.max_steps):
                    _, _, done, timeout, info = e.step(np.zeros(6))
                    if done or timeout:
                        break
                self.assertEqual(info['termination_reason'], 'success')
                r = e.robot
                _, _, depth = physical_status(r.poses, r.velocities, r.gripped)
                self.assertGreaterEqual(depth, .038)

    def test_true_boundary_is_supervised_even_when_measurement_looks_safe(self):
        e = self.env
        e.set_level(0)
        bias = Conditions(bias_xy_yaw=((0., -.0008, 0.), (0., 0., 0.)))
        with patch('realman_rl_simtoreal.tasks.insertion.env.sample_conditions', return_value=bias):
            e.reset(seed=8)
        e.robot.data.qpos[20] = .0053
        _, _, done, _, info = e.step(np.zeros(6))
        self.assertTrue(done)
        self.assertGreater(ContactHistory.margins(e.sensors)[0], 0.)
        self.assertEqual(info['termination_reason'], 'out_of_bounds')
