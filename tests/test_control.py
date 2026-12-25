import unittest

import mujoco
import numpy as np

from realman_rl_simtoreal import simulation as model_api
from realman_rl_simtoreal.control import (
    Kinematics,
    angle_to_width,
    limit_tcp_request,
    rotation_vector,
    width_to_angle,
)


class KinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.jids, cls.aids = model_api.load_model()

    def setUp(self):
        self.kin = Kinematics(self.model)

    def test_a_fk_home_and_site_definition(self):
        kin, model = self.kin, self.model
        p, rotation = kin.fk(kin.home_q)
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(np.isfinite(rotation).all())
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-14)
        self.assertAlmostEqual(np.linalg.det(rotation), 1)
        sid = model.site("ee_site").id
        self.assertEqual(model.site_bodyid[sid], model.body("link_6").id)
        np.testing.assert_array_equal(model.site_pos[sid], [0, 0, 0])
        np.testing.assert_array_equal(model.site_quat[sid], [1, 0, 0, 0])
        d = model_api.initialize(model)
        np.testing.assert_allclose(p, d.xpos[model.body("link_6").id], atol=1e-14)
        p[:] = 99  # Return values do not alias the private MuJoCo buffers.
        self.assertLess(np.max(np.abs(kin.fk(kin.home_q)[0])), 2)

    def test_fk_ik_do_not_mutate_live_data_or_model(self):
        d = model_api.initialize(self.model)
        snapshots = {name: getattr(d, name).copy() for name in ("qpos", "qvel", "ctrl", "qacc", "site_xpos")}
        model_mass = self.model.body_mass.copy()
        target = self.kin.home_position + [0.005, 0, 0]
        self.kin.jacobian(self.kin.home_q)
        self.assertTrue(self.kin.solve_ik(target, self.kin.home_q).success)
        for name, value in snapshots.items():
            np.testing.assert_array_equal(getattr(d, name), value)
        np.testing.assert_array_equal(self.model.body_mass, model_mass)
        self.assertEqual(d.time, 0)

    def test_jacobian_matches_translation_and_rotation_finite_differences(self):
        kin = self.kin
        q = kin.home_q + np.deg2rad([1, -1, 2, -1, 1, -2])
        jp, jr = kin.jacobian(q)
        epsilon = 1e-6
        for i in range(6):
            dq = np.eye(6)[i] * epsilon
            pp, rp = kin.fk(q + dq)
            pm, rm = kin.fk(q - dq)
            np.testing.assert_allclose(jp[:, i], (pp - pm) / (2 * epsilon), atol=2e-9, rtol=0)
            np.testing.assert_allclose(jr[:, i], rotation_vector(rp, rm) / (2 * epsilon), atol=2e-9, rtol=0)

    def test_rotation_error_near_zero_and_pi(self):
        for angle in (1e-8, 0.4, np.pi - 1e-8, np.pi):
            quat = np.array([np.cos(angle / 2), np.sin(angle / 2), 0, 0])
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, quat)
            error = rotation_vector(matrix.reshape(3, 3), np.eye(3))
            self.assertTrue(np.isfinite(error).all())
            self.assertAlmostEqual(np.linalg.norm(error), angle, places=7)

    def test_b_fk_ik_full_pose_roundtrip(self):
        kin = self.kin
        for offsets in ([1, -1, 1, 1, -1, 1], [-1, 1, -2, 1, 2, -1], [2, 0, 0, -1, 0, 1]):
            with self.subTest(offsets=offsets):
                goal_q = kin.home_q + np.deg2rad(offsets)
                target, rotation = kin.fk(goal_q)
                result = kin.solve_ik(target, kin.home_q, rotation)
                self.assertTrue(result.success, result)
                actual, actual_rotation = kin.fk(result.q)
                self.assertLessEqual(np.linalg.norm(actual - target), 1e-5)
                self.assertLessEqual(np.linalg.norm(rotation_vector(rotation, actual_rotation)), 1e-4)
                self.assertLess(np.max(np.abs(result.q - kin.home_q)), np.deg2rad(5))

    def test_d_unreachable_target_returns_failure_without_angles(self):
        result = self.kin.solve_ik([10, 10, 10], self.kin.home_q)
        self.assertFalse(result.success)
        self.assertIsNone(result.q)
        self.assertIn("reach bound", result.reason)
        self.assertEqual(result.iterations, 0)

    def test_width_angle_roundtrip(self):
        for a in np.linspace(0, 0.82, 51):
            self.assertAlmostEqual(width_to_angle(angle_to_width(a)), a)

    def test_speed_norm_limit(self):
        delta = limit_tcp_request(np.ones(3), speed_limit_m_s=0.05, control_period_s=0.05)
        self.assertAlmostEqual(np.linalg.norm(delta), 0.0025)
