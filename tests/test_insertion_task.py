"""插入几何、边界及非特权观测的离线回归。"""
import unittest
import numpy as np

from realman_rl_simtoreal.robot.control.insertion import combine, guidance
from realman_rl_simtoreal.robot.control.kinematics import rotation_matrix
from realman_rl_simtoreal.tasks.insertion.config import CENTER, TABLE
from realman_rl_simtoreal.tasks.insertion.geometry import (
    LEVELS, boundary_margin, matrices, physical_status, sample_sides,
)
from realman_rl_simtoreal.tasks.insertion.policy_io import Sensors, decode


class TaskTests(unittest.TestCase):
    def test_joint_sampling_and_nominal_pose(self):
        rng = np.random.default_rng(324)
        np.testing.assert_allclose(sample_sides(rng, 0), [[.3175, 0., 0.], [.3825, 0., 0.]])
        for level, (dx, dy, yaw) in enumerate(LEVELS):
            for _ in range(100):
                s = sample_sides(rng, level)
                half = .02*(abs(np.sin(s[:, 2]))+abs(np.cos(s[:, 2])))
                self.assertTrue(np.all(abs(s[:, :2]-CENTER)+half[:, None] <= [.060, .025]))
                self.assertGreater(s[1, 0]-s[0, 0], half.sum())
                self.assertLessEqual(max(abs(s[:, 2])), np.deg2rad(yaw))
                self.assertLessEqual(max(abs(s[:, 1])), dy/1000)
                self.assertLessEqual(max(abs(s[:, 0]-[.3175, .3825])), dx/1000+1e-12)

    def test_boundary_uses_full_projection_even_when_tipped(self):
        centers = np.array([[.3175, 0., .77], [.3825, 0., .77]])
        rotations = matrices(np.array([[1., 0., 0., 0.]]*2))
        self.assertAlmostEqual(boundary_margin(centers, rotations), .005)
        centers[0, 1] = .0051
        self.assertLess(boundary_margin(centers, rotations), 0)
        centers[0, 1] = 0.
        for axis in ([.5, 0., 0.], [0., 0., .5]):
            rotations[0] = rotation_matrix(np.array(axis))
            self.assertLess(boundary_margin(centers, rotations), 0)

    def test_false_success_bypass_and_transient_boundary(self):
        poses = np.zeros((6, 3, 7))
        poses[:, :, :3] = [[.35, 0., TABLE+.036], [.3175, 0., .77], [.3825, 0., .77]]
        poses[:, :, 3] = 1.
        poses[1, 0, 1] = .05      # 绕过侧块
        poses[2, 0, 2] += .04    # 搁在顶部
        poses[3, 1, 1] = .0051   # 只越界一个物理步
        poses[4, 0, 0] = .393    # 插入块已在外侧
        margin, passed, depth = physical_status(poses, np.zeros((6, 3, 6)), np.ones(6, bool))
        self.assertLess(margin.min(), 0.)
        np.testing.assert_array_equal(passed, [True, False, False, False, False, True])
        self.assertAlmostEqual(depth, .039)

    def test_contact_adaptation_and_residual_authority(self):
        args = (np.array([.35, 0., .025]), np.eye(3), np.array([.35, 0., .77]),
                np.array([1., 0., 0.]), .025)
        free = guidance(*args, 0., np.zeros(3))
        loaded = guidance(*args, 1., np.zeros(3))
        self.assertLess(free[2], 0.)
        self.assertGreaterEqual(loaded[2], 0.)
        offset = np.array([0., 0., -.044])
        s = Sensors(np.array([.35, 0., TABLE+.069]), np.diag([1., -1., -1.]),
                    args[0], .04, np.zeros(6), np.array([[.3175, 0., .77], [.3825, 0., .77]]),
                    np.stack([np.eye(3)]*2))
        correction = decode(np.ones(6), s)
        delta, turn = combine(free, correction, offset)
        self.assertTrue((turn[1:] > 0.).all())
        s.wrench[0] = .5
        self.assertLess(decode(np.ones(6), s)[0], correction[0])
        tip_change = delta+rotation_matrix(turn)@offset-offset
        np.testing.assert_allclose(tip_change, free[:3]+correction[:3])


if __name__ == '__main__':
    unittest.main()
