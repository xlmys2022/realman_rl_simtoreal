"""验证名义 ABS 场景及分区底面的物理行为、极限预夹持与带载运动。"""
import argparse
from pathlib import Path
from itertools import product
import numpy as np
import mujoco

from realman_rl_simtoreal.tasks.insertion.env import InsertionEnv
from realman_rl_simtoreal.robot.perception.insertion import locate_sides
from realman_rl_simtoreal.simulation.physics.model import require
from realman_rl_simtoreal.tasks.insertion.config import BLOCK, DENSITY, PEG, TABLE, TIP_OFFSET, InsertionConfig
from realman_rl_simtoreal.tasks.insertion.uncertainty import Conditions
from realman_rl_simtoreal.tasks.insertion.geometry import boundary_margin, matrices
from realman_rl_simtoreal.common.artifacts import write_json


def check_visibility():
    """单独核对两处视野。第二帧只用于离线诊断，不交给环境。"""
    env = InsertionEnv(level=5, config=InsertionConfig(uncertainty=4))
    try:
        env.reset(seed=108)
        camera = env.robot.camera
        origin, axes = camera.base_pose()
        top = TABLE+BLOCK[2]-origin[2]
        initial = locate_sides(camera.frame, BLOCK[0], top)
        handoff = locate_sides(camera.capture(), BLOCK[0], top)
        require(all(initial) and env.estimate.captures == 1, 'Invalid initial RGB-D capture')
        centers = np.array([origin + axes @ m[0] for m in initial])
        return dict(seed=108, approach_s=env.approach_steps*env.config.control_period,
                    raw_xy_error_mm=(1000*(centers[:, :2]-env.initial[:, :2])).tolist(),
                    raw_yaw_error_deg=np.rad2deg([m[1]-a[2] for m, a in zip(initial, env.initial)]).tolist(),
                    handoff_visible=[m is not None for m in handoff],
                    controller_frames=env.estimate.captures)
    finally:
        env.close()


def check():
    env = InsertionEnv(level=0)
    env.reset(seed=0)
    robot = env.robot
    model = robot.model
    mass = {}
    for joint, size in zip(robot.objects, (PEG, BLOCK, BLOCK)):
        body = model.body(joint.bodyid[0])
        require(joint.type[0] == mujoco.mjtJoint.mjJNT_FREE and not model.body_gravcomp[body.id], joint.name)
        length = np.asarray(size)
        expected = length.prod()*DENSITY
        inertia = expected*(length@length-length**2)/12
        require(np.isclose(body.mass[0], expected) and np.allclose(body.inertia, inertia, atol=1e-12),
                'Inconsistent ABS mass or inertia')
        mass[body.name] = float(body.mass[0]*1000)
    require(np.all(model.eq_type == mujoco.mjtEq.mjEQ_JOINT), 'Unexpected rigid-body constraint')

    def relative():
        tcp, tool = robot.tcp_pose()
        return tool.T @ (robot.data.qpos[12:15]-tcp)

    reference = relative()
    results = {}
    for phase, n in [('static', 100), ('motion', 60)]:
        slip = speed = mimic = penetration = 0.
        weakest = np.inf
        for i in range(n):
            # 静态保持 5 s，随后依次进行带载平移、俯仰、横滚和偏航往返。
            delta = np.zeros(6)
            if phase == 'motion':
                delta[i//10] = (1 if i%10 < 5 else -1)*(.001 if i < 30 else .003)
            env.servo.execute(delta[:3], robot.width, delta_rotation=delta[3:])
            require(not robot.failure and robot.gripped.all(), f'Unstable grip: {robot.failure}')
            margin = boundary_margin(robot.poses[:, 1:, :3], matrices(robot.poses[:, 1:, 3:]))
            require(margin.min() >= 0, 'Block out of bounds')
            slip = max(slip, np.linalg.norm(relative()-reference))
            weakest = min(weakest, robot.policy.grip(model, robot.data).min())
            speed = max(speed, robot.peak_speed)
            mimic = max(mimic, robot.mimic)
            penetration = max(penetration, robot.penetration)
        require(slip < .001 and weakest > .1, 'Excessive slip or loss of preload')
        results[phase] = dict(duration_s=n*env.config.control_period, max_slip_mm=slip*1000,
                              min_pad_n=weakest, peak_mimic_rad=mimic, peak_jaw_speed_rad_s=speed,
                              peak_penetration_mm=penetration*1000)
    env.close()
    return dict(mass_g=mass, **results)


def check_uncertainty():
    env = InsertionEnv(level=0, config=InsertionConfig(uncertainty=4))
    env.reset(seed=0)
    robot = env.robot
    weakest, slip, tip_error = np.inf, 0., np.zeros(3)
    for signs in product((-1, 1), repeat=3):
        grip = tuple(np.array(signs)*[.00045, .00075, np.deg2rad(.65)])
        conditions = Conditions(masses=(.042, .094), floor_mu=(.20, .56),
                                rail_delta=(.10, -.18), grip_x_z_pitch=grip)
        robot.prepare(env.initial, conditions=conditions)
        tcp, tool = robot.tcp_pose()
        relative = tool.T @ (robot.data.qpos[12:15]-tcp)
        bottom = robot.data.qpos[12:15] - robot.data.body('target_object').xmat.reshape(3, 3)[:, 2]*.035
        tip_error = np.maximum(tip_error, abs(tool.T @ (bottom-tcp)-[0., 0., TIP_OFFSET]))
        for _ in range(10):
            robot.integrate(robot.home, robot.steps)
            require(not robot.failure and robot.gripped.all(), 'Unstable offset grip')
            weakest = min(weakest, robot.policy.grip(robot.model, robot.data).min())
            tcp, tool = robot.tcp_pose()
            slip = max(slip, np.linalg.norm(tool.T @ (robot.data.qpos[12:15]-tcp)-relative))
    require(weakest > .1 and slip < .001, 'Offset grip slipped')
    # 独立的自由滑动诊断，只给一次相同初速。材料朝向相反应导致相反方向的转动。
    robot.prepare(env.initial, conditions=Conditions(rail_delta=(.23, -.23)))
    robot.data.qvel[[18, 24]] = .07
    robot.integrate(robot.home, robot.steps)
    quat = robot.poses[-1, 1:, 3:]
    yaw = np.rad2deg(2*np.arctan2(quat[:, 3], quat[:, 0]))
    require(not robot.failure and yaw[0] > .05 and yaw[1] < -.05, 'Unexpected friction torque')
    env.close()
    return dict(grip_corners=8, min_pad_n=weakest, max_slip_mm=1000*slip,
                max_abs_tip_error_mm=(1000*tip_error).tolist(), slide_yaw_deg=yaw.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path)
    parser.add_argument('--uncertainty', action='store_true', help='同时检查夹持极值与支承带')
    args = parser.parse_args()
    result = check()
    result['vision'] = check_visibility()
    if args.uncertainty:
        result['uncertainty'] = check_uncertainty()
    if args.json:
        write_json(args.json, result)
    print(result)
