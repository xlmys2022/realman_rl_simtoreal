"""验证三块实心 ABS 的质量惯量、自由度、预夹持及带载运动。"""
import argparse
from pathlib import Path
import numpy as np
import mujoco

from realman_rl_simtoreal.envs.insertion.insertion_env import InsertionEnv
from realman_rl_simtoreal.simulation.physics.model import require
from realman_rl_simtoreal.tasks.insertion.config import BLOCK, DENSITY, PEG
from realman_rl_simtoreal.tasks.insertion.geometry import boundary_margin, matrices
from realman_rl_simtoreal.utils.artifacts import write_json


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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    result = check()
    if args.json:
        write_json(args.json, result)
    print(result)
