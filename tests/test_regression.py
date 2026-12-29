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

    def test_insertion_geometry_contract(self):
        from realman_rl_simtoreal import settings
        from realman_rl_simtoreal.insertion import InsertionConfig, contract
        from realman_rl_simtoreal.preflight import InsertionSite

        cfg = contract(InsertionConfig(**settings('insertion')['environment']))
        site = InsertionSite()
        g = site.geometry
        self.assertEqual(cfg['area_half_m'], [.065, .030])
        self.assertEqual(cfg['boundary_reserve_m'], site.servo['boundary_reserve_m'])
        self.assertEqual(cfg['max_push_m'], site.servo['max_push_m'])
        np.testing.assert_allclose(cfg['peg_m'], g.peg)
        np.testing.assert_allclose(cfg['side_m'], 2 * g.side_half)
        np.testing.assert_allclose(cfg['tip_tcp_m'], g.tip_tcp)
        self.assertEqual(cfg['task'], 'insertion_v4')

    def test_closed_fingertips_seat_and_table_in_flange_frame(self):
        import mujoco
        from realman_rl_simtoreal import INSERTION_SCENE
        from realman_rl_simtoreal.preflight import InsertionSite

        site = InsertionSite()
        model = mujoco.MjModel.from_xml_path(str(INSERTION_SCENE))
        data = mujoco.MjData(model)  # qpos0 的夹爪关节均为零，对应完全闭合
        mujoco.mj_fwdPosition(model, data)
        tcp, flange = data.site('grasp_site'), data.site('ee_site')
        axis = tcp.xmat.reshape(3, 3)[:, 2]
        np.testing.assert_allclose(tcp.xpos - flange.xpos, axis * .256, atol=1e-9)
        table = data.geom('support_top').xpos[2] + model.geom('support_top').size[2]
        self.assertAlmostEqual(table - data.body('base_link').xpos[2], site.table)
        self.assertAlmostEqual(site.table, -.0398)
        self.assertAlmostEqual(site.table + site.geometry.tip_tcp[2], -.009073)
        # 直接投影碰撞网格，避免从待验的 TCP 常量反推指尖。
        for name, expected in [('4C2_Link5', 0.), ('4C2_Link6', 0.), ('4C2_baselink', -.044273)]:
            geom = data.geom(name + '_collision')
            mesh = model.mesh(name)
            start = mesh.vertadr[0]
            vertices = model.mesh_vert[start:start + mesh.vertnum[0]]
            projected = (geom.xpos - tcp.xpos) @ axis + vertices @ (geom.xmat.reshape(3, 3).T @ axis)
            self.assertAlmostEqual(projected.max(), expected, places=7)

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
