"""插入几何、边界及非特权观测的离线回归。"""

import unittest

import numpy as np

from realman_rl_simtoreal import settings
from realman_rl_simtoreal.control import rotation_matrix
from realman_rl_simtoreal.insertion import (
    AREA_HALF,
    BOUNDARY_RESERVE,
    CENTER,
    ContactGuide,
    ContactSettings,
    DOWN,
    LEVELS,
    Sensors,
    SlotEstimate,
    TABLE,
    TIP_OFFSET,
    boundary_margin,
    combine,
    decode,
    guidance,
    matrices,
    physical_status,
    sample_sides,
)
from realman_rl_simtoreal.lift import LiftConfig, decode_cartesian_action
from realman_rl_simtoreal.policy import make_env
from realman_rl_simtoreal.reach import ReachEnv, encode_reach


class TaskTests(unittest.TestCase):
    def test_joint_sampling_and_nominal_pose(self):
        rng = np.random.default_rng(324)
        np.testing.assert_allclose(sample_sides(rng, 0), [[0.315, 0.0, 0.0], [0.385, 0.0, 0.0]])
        for level, (dx, dy, yaw) in enumerate(LEVELS):
            for _ in range(100):
                s = sample_sides(rng, level)
                half = 0.022 * (abs(np.sin(s[:, 2])) + abs(np.cos(s[:, 2])))
                self.assertTrue(np.all(abs(s[:, :2] - CENTER) + half[:, None] + BOUNDARY_RESERVE <= AREA_HALF))
                self.assertGreater(s[1, 0] - s[0, 0], half.sum())
                self.assertLessEqual(max(abs(s[:, 2])), np.deg2rad(yaw))
                self.assertLessEqual(max(abs(s[:, 1])), dy / 1000)
                self.assertLessEqual(max(abs(s[:, 0] - [0.315, 0.385])), dx / 1000 + 1e-12)

    def test_boundary_uses_full_projection_even_when_tipped(self):
        centers = np.array([[0.315, 0.0, 0.7705], [0.385, 0.0, 0.7705]])
        rotations = matrices(np.array([[1.0, 0.0, 0.0, 0.0]] * 2))
        self.assertAlmostEqual(boundary_margin(centers, rotations), 0.008)
        centers[0, 1] = 0.0081
        self.assertLess(boundary_margin(centers, rotations), 0)
        centers[0, 1] = 0.002
        for axis in ([0.5, 0.0, 0.0], [0.0, 0.0, 0.5]):
            rotations[0] = rotation_matrix(np.array(axis))
            self.assertLess(boundary_margin(centers, rotations), 0)

    def test_false_success_bypass_and_transient_boundary(self):
        poses = np.zeros((6, 3, 7))
        poses[:, :, :3] = [[0.35, 0.0, TABLE + 0.0385], [0.315, 0.0, 0.7705], [0.385, 0.0, 0.7705]]
        poses[:, :, 3] = 1.0
        poses[1, 0, 1] = 0.05  # 绕过侧块
        poses[2, 0, 2] += 0.04  # 搁在顶部
        poses[3, 1, 1] = 0.0085  # 超出任务区但仍有充分横向重叠
        poses[4, 0, 0] = 0.393  # 插入块已在外侧
        margin, passed, depth = physical_status(poses, np.zeros((6, 3, 6)), np.ones(6, bool))
        self.assertAlmostEqual(margin.min(), -0.0005)
        np.testing.assert_array_equal(passed, [True, False, False, True, False, True])
        self.assertAlmostEqual(depth, 0.040)

    def test_stall_counts_only_contact_and_switches_after_no_progress(self):
        centers = np.array([[.3185, 0., .7705], [.3815, 0., .7705]])
        def sample(x):
            p = np.array([.35 + x, 0., TABLE + TIP_OFFSET + .040])
            return Sensors(p, np.array(DOWN), p, .044, np.zeros(6), centers, np.stack([np.eye(3)] * 2))

        free, touch = sample(-.002), sample(0.)
        guide = ContactGuide.start(free)
        guide.direction = 1
        for _ in range(20):
            guide.update(free, guide.margins(free))
        self.assertTrue(guide.push)
        self.assertEqual(guide.stalled, 0)
        for _ in range(4):
            guide.update(touch, guide.margins(touch))
        self.assertEqual(guide.stalled, 4)
        guide.update(free, guide.margins(free))
        self.assertEqual(guide.stalled, 0)
        for _ in range(14):
            guide.update(touch, guide.margins(touch))
        self.assertTrue(guide.retract and guide.retry)
        self.assertEqual(guide.stalled, 0)

    def test_effective_push_crosses_area_then_opens_for_trial(self):
        def sample(dx):
            centers = np.array([[.328, 0., .7705], [.391 + dx, 0., .7705]])
            p = np.array([.35 + .014, 0., TABLE + TIP_OFFSET + .040])
            return Sensors(p, np.array(DOWN), p, .044, np.zeros(6), centers, np.stack([np.eye(3)] * 2))

        guide = ContactGuide.start(sample(0.))
        guide.direction, guide.push = 1, True
        for i in range(8):
            s = sample(i * .00025)
            self.assertLess(guide.margins(s)[1], 0)
            guide.update(s, guide.margins(s))
            self.assertTrue(guide.push)
            self.assertFalse(guide.retry)
        s = sample(.002)
        guide.update(s, guide.margins(s))
        self.assertTrue(guide.opened)
        self.assertFalse(guide.push or guide.retry)

    def test_light_push_needs_motion_geometry_and_consistent_force(self):
        settings = ContactSettings(period_s=.1, lateral_n=.30, light_push_n=.055)
        for sign in (-1, 1):
            centers = np.array([[.3175, 0., .7705], [.3825, 0., .7705]])
            estimate = SlotEstimate.stationary(centers, np.stack([np.eye(3)] * 2), .044, [1., 1.], 0.)

            def sample(x, force, z=.040):
                p = np.array([.35 + sign * x / 1000, 0., TABLE + TIP_OFFSET + z])
                return Sensors(p, np.array(DOWN), p, .044, np.array([force, 0., 0., 0., 0., 0.]),
                               estimate.centers.copy(), estimate.rotations)

            before = sample(-1., 0.)
            guide = ContactGuide.start(before, settings)
            guide.direction, guide.push = sign, True
            for current in (sample(.1, .4), sample(.3, .4, .043), sample(.3, .4),
                            sample(.4, .001), sample(.5, .20), sample(.6, .002),
                            sample(.7, -.074), sample(.8, .074), sample(.9, .074)):
                self.assertEqual(estimate.propagate(before, current, guide), 0.)
                before = current
            self.assertAlmostEqual(estimate.propagate(before, sample(1., .074), guide), .0003)
            self.assertAlmostEqual(estimate.centers[int(sign > 0), 0] - centers[int(sign > 0), 0], sign * .0003)
            self.assertAlmostEqual(estimate.propagate(sample(1., .074), sample(1.1, .074), guide), .0001)
            guide.retract = True
            self.assertEqual(estimate.propagate(sample(1., .4), sample(1.2, .4), guide), 0.)

    def test_push_force_uses_slot_axis_not_tilted_tool_x(self):
        tool = rotation_matrix([0., .095, 0.]) @ DOWN
        p = np.array([.35, 0., TABLE + TIP_OFFSET + .04])
        wrench = np.r_[tool.T @ [.074, 0., 1.], np.zeros(3)]
        s = Sensors(p, tool, p, .044, wrench, np.array([[.317, 0., .77], [.383, 0., .77]]),
                    np.stack([np.eye(3)] * 2))
        self.assertAlmostEqual(s.push_force, .074)
        self.assertNotAlmostEqual(s.wrench[0], .074)

    def test_bottom_contact_and_tilted_corner(self):
        poses = np.zeros((2, 3, 7))
        poses[:, :, :3] = [[.35, 0., TABLE + .0375], [.315, 0., .7705], [.385, 0., .7705]]
        poses[:, :, 3] = 1.
        # 倾斜 3° 的高角仍在 2 mm 内，低角却已穿桌。
        half = np.deg2rad(1.5)
        poses[1, 0, 3:] = [np.cos(half), np.sin(half), 0., 0.]
        _, good, _ = physical_status(poses, np.zeros((2, 3, 6)), np.ones(2, bool))
        np.testing.assert_array_equal(good, [True, False])

    def test_contact_adaptation_and_residual_authority(self):
        args = (
            np.array([0.35, 0.0, 0.025]),
            np.eye(3),
            np.array([0.35, 0.0, 0.7705]),
            np.array([1.0, 0.0, 0.0]),
            0.025,
        )
        free = guidance(*args, 0.0, np.zeros(3))
        loaded = guidance(*args, 1.0, np.zeros(3))
        self.assertLess(free[2], 0.0)
        self.assertGreaterEqual(loaded[2], 0.0)
        offset = np.array([0.0, 0.0, -TIP_OFFSET])
        s = Sensors(
            np.array([0.35, 0.0, TABLE + TIP_OFFSET + 0.025]),
            np.diag([1.0, -1.0, -1.0]),
            args[0],
            0.044,
            np.zeros(6),
            np.array([[0.315, 0.0, 0.7705], [0.385, 0.0, 0.7705]]),
            np.stack([np.eye(3)] * 2),
        )
        correction = decode(np.ones(6), s)
        delta, turn = combine(free, correction, offset)
        self.assertTrue((turn[1:] > 0.0).all())
        s.wrench[0] = 0.5
        self.assertLess(decode(np.ones(6), s)[0], correction[0])
        tip_change = delta + rotation_matrix(turn) @ offset - offset
        np.testing.assert_allclose(tip_change, free[:3] + correction[:3])


class TaskBehavior(unittest.TestCase):
    def test_reach_reset_and_target_sequence(self):
        e = ReachEnv()
        self.addCleanup(e.close)
        o, _ = e.reset(seed=191000)
        goals = np.array(e.goal_plan)
        self.assertEqual(len(goals), e.goals_per_episode)
        self.assertTrue(e.observation_space.contains(o))
        np.testing.assert_array_equal(o['desired_goal'], goals[0])
        e.step(np.zeros(3))
        e.reset(seed=191000)
        np.testing.assert_array_equal(goals, e.goal_plan)

    def test_reach_encoding(self):
        zero = np.zeros(3)
        x = np.array([0.001, 0.002, 0.003])
        obs = encode_reach(zero, x, 2 * x)
        np.testing.assert_allclose(obs['observation'], np.arcsinh(np.r_[x, x] * 1000))

    def test_lift_incremental_jaw_saturation(self):
        c = LiftConfig(**settings('lift')['environment'])
        req = decode_cartesian_action([0, 0, 0, -1], c, c.jaw_margin)
        self.assertAlmostEqual(req.jaw_width_m, c.jaw_margin)
        with self.assertRaises(ValueError):
            decode_cartesian_action([np.nan, 0, 0, 0], c, 0.02)

    def test_traditional_insertion(self):
        e = make_env('insertion', settings('insertion')['environment'])
        self.addCleanup(e.close)
        e.reset(seed=108)
        for _ in range(e.config.max_steps):
            _, _, done, timeout, info = e.step(np.zeros(6, dtype=np.float32))
            if done or timeout:
                break
        self.assertTrue(info['is_success'])
        self.assertGreaterEqual(info['hold_s'], e.config.hold_seconds)
