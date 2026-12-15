"""三个自由刚体的仿真执行器，任务判据与观测编码由上层负责。"""
from copy import copy

import mujoco
import numpy as np

from ...robot.control.kinematics import ToolKinematics
from ...common.paths import INSERTION_SCENE
from ...robot.model.gripper import SIGNS, width_to_angle, angle_to_width
from ...robot.model.realman_config import REALMAN_TABLETOP
from ...robot.perception.calibration import DEFAULT_CALIBRATION, load_calibration
from ..devices.camera_geometry import OPTICAL_TO_MUJOCO
from ..devices.mujoco_rgbd_camera import MujocoRgbdCamera
from ..devices.mujoco_gripper import Gripper
from ..physics.insertion_randomization import apply_dynamics, place_peg, rail_scene
from ..physics.insertion_contact import InsertionContacts
from ..physics.model import initialize, load_model, require


def wrist_scene(scene):
    """只添加光学坐标系，不添加相机质量、几何体或关节。"""
    spec = scene if isinstance(scene, mujoco.MjSpec) else mujoco.MjSpec.from_file(str(scene))
    cfg = REALMAN_TABLETOP
    calibration = load_calibration(DEFAULT_CALIBRATION)
    require(calibration.camera_serial == cfg.camera_serial, 'Unexpected wrist camera')
    pose = calibration.camera_to_flange()
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, (pose[:3, :3] @ OPTICAL_TO_MUJOCO).ravel())
    w, h = cfg.camera_width, cfg.camera_height
    spec.body('link_6').add_camera(
        name='wrist_rgb', pos=pose[:3, 3], quat=quat, resolution=[w, h],
        sensor_size=[.0064, .0048], focal_pixel=[cfg.camera_fx_px, cfg.camera_fy_px],
        principal_pixel=[(w-1)/2-cfg.camera_cx_px, (h-1)/2-cfg.camera_cy_px])
    return spec


class InsertionRuntime:
    def __init__(self, config, start, down):
        self.config = config
        scene = INSERTION_SCENE if config.uncertainty is None else rail_scene(INSERTION_SCENE)
        self.model, self.joint_ids, self.actuator_ids = load_model(wrist_scene(scene), gravity_compensation=True)
        self.camera = MujocoRgbdCamera(self, depth_unit_m=REALMAN_TABLETOP.depth_unit_m)
        model = self.model
        # IK 和参考预检使用独立的名义模型，不能访问每回合的质量、摩擦或物体真值。
        self.nominal = copy(model)
        self.start = np.array(start)
        self.kinematics = ToolKinematics(self.nominal, 'grasp_site')
        self.policy = InsertionContacts(model)
        self._probe = mujoco.MjData(self.nominal)
        self._prepared = False
        self.data = initialize(model)
        self.gripper = Gripper(model, self.data, contact_policy=self.policy)
        self.width = angle_to_width(.1)
        self.dt = model.opt.timestep
        self.steps = round(config.control_period / self.dt)
        require(np.isclose(self.dt, config.physics_timestep) and self.steps > 0
                and np.isclose(self.steps*self.dt, config.control_period), 'Invalid simulation clock')
        # 从场景名称查找索引，三自由关节的顺序与批量几何检查一致。
        self.objects = [model.joint(name+'_free') for name in ('target', 'left', 'right')]
        require([j.qposadr[0] for j in self.objects] == [12, 19, 26]
                and [j.dofadr[0] for j in self.objects] == [12, 18, 24]
                and np.array_equal(self.actuator_ids, np.arange(6))
                and np.array_equal(self.kinematics.qadr, np.arange(6))
                and (model.nq, model.nv, model.nu, model.nsensordata) == (33, 30, 7, 6),
                'Unexpected joint, actuator or sensor layout')
        ik = self.kinematics.solve_ik(np.array(start), np.deg2rad([0, 6, 89, 0, 85, -180]),
                                      np.array(down), position_tolerance=1e-9, seed_weight=1e-7)
        require(ik.success, 'Unreachable pregrasp')
        self.home = ik.q
        self._cached = None

    def prepare(self, sides, *, cache=False, conditions=None, tip_offset=.044):
        d, model = self.data, self.model
        self._prepared = False
        if conditions is not None:
            apply_dynamics(model, d, conditions)
            cache = False  # 夹持变换变化时不可复用名义预夹持状态。
        mujoco.mj_resetDataKeyframe(model, d, model.key('home').id)
        if cache and self._cached is not None:
            d.qpos[:19], d.qvel[:18], d.ctrl[:] = self._cached
        else:
            d.qpos[:6] = d.ctrl[:6] = self.home
            # 初始每个指垫约 10 µm 预压，防止浮点误差导致单侧首先承载。
            for name, sign in SIGNS.items():
                d.joint(name).qpos[:] = sign * width_to_angle(.03998)
            d.ctrl[-1] = width_to_angle(self.width)
            grip = conditions.grip_x_z_pitch if conditions else (0., 0., 0.)
            place_peg(d, grip, self.start, tip_offset)
            mujoco.mj_forward(model, d)
            self.integrate(self.home, round(.35/self.dt))
            require(not self.failure, f'Pregrasp failed: {self.failure}')
            if cache:
                self._cached = (d.qpos[:19].copy(), d.qvel[:18].copy(), d.ctrl.copy())
        for joint, (x, y, yaw) in zip(self.objects[1:], sides, strict=True):
            pose = d.joint(joint.name).qpos
            pose[:2] = x, y
            pose[3:] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
            pose[2] = model.qpos0[joint.qposadr[0]+2]
        d.qvel[18:] = 0.
        d.time = 0.
        d.qacc_warmstart[:] = 0.
        mujoco.mj_forward(model, d)
        self.integrate(self.home, round(.05/self.dt))
        require(not self.failure and min(self.policy.grip(model, d)) > .1
                and np.linalg.norm(d.qvel[12:15]) < .001, 'Unstable reset')
        self.tare = self.wrench.copy()
        self._prepared = True

    def get_joint_state(self):
        return dict(position_rad=self.data.qpos[:6].copy(), velocity_rad_s=self.data.qvel[:6].copy(),
                    reference_rad=self.data.ctrl[:6].copy())

    def tcp_pose(self):
        site = self.kinematics.site_id
        return self.data.site_xpos[site].copy(), self.data.site_xmat[site].reshape(3, 3).copy()

    def update_probe(self, sensors, nominal_center_offset):
        """只把可观测位姿写入静态探针。指爪按测量开口和连杆几何重建。"""
        probe = self._probe
        self._center_offset = nominal_center_offset
        angle = width_to_angle(sensors.width)
        for name, sign in SIGNS.items():
            probe.joint(name).qpos[:] = sign*angle
        for i, name in enumerate(('left_free', 'right_free')):
            pose = probe.joint(name).qpos
            pose[:3] = sensors.centers[i]
            mujoco.mju_mat2Quat(pose[3:], sensors.rotations[i].ravel())

    def reference_is_safe(self, target):
        probe = self._probe
        probe.qpos[:6] = target
        # 待检位姿的夹持块只用名义变换。真实接触只能在推进后终止回合。
        pos, tool = self.kinematics.fk(target)
        probe.qpos[12:15] = pos+tool[:, 2]*self._center_offset
        mujoco.mju_mat2Quat(probe.qpos[15:19], (tool @ np.diag([1., -1., -1.])).ravel())
        mujoco.mj_fwdPosition(self.nominal, probe)
        if (self.policy.types(probe) == 0).any():
            return False, 'robot_collision'
        return True, None

    def advance(self, target, width, observer=None):
        require(abs(width-self.width) < 1e-9, 'Insertion keeps the gripper preloaded')
        require(np.max(abs(target-self.data.ctrl[:6])) <= self.config.joint_step+1e-9,
                'Joint command exceeds rate limit')
        self.integrate(target, self.steps)
        if observer:
            observer(self)

    def integrate(self, target, steps):
        """复用关节插值规律。记录所有物理步以捕获两个控制周期之间的越界和掉块。"""
        d, model = self.data, self.model
        alpha = np.arange(1, steps+1)[:, None] / steps
        commands = d.ctrl[:6] + (target-d.ctrl[:6]) * alpha**2 * (3-2*alpha)
        # 六轴、六个夹爪铰链、三个自由关节。夹爪命令全程恒定，物块只由 mj_step 推进。
        history = np.empty((steps, model.nq+model.nv+model.nsensordata+2))
        q, v, wrench, pads = np.split(history, [model.nq, model.nq+model.nv, history.shape[1]-2], axis=1)
        self.failure = None
        self.penetration = 0.
        self.pushed = False
        start = d.time
        for i, cmd in enumerate(commands):
            d.ctrl[:6] = cmd
            mujoco.mj_step(model, d)
            q[i], v[i], wrench[i] = d.qpos, d.qvel, d.sensordata
            kinds = self.policy.types(d)
            counts = np.bincount(kinds, minlength=5)
            pads[i] = counts[1:3]
            self.pushed |= bool(counts[4])
            if counts[0]:
                self.failure = 'robot_collision'
            depth = -d.contact.dist.min(initial=0.)
            self.penetration = max(self.penetration, depth)
            if depth > .0002 and np.any(d.contact.dist < -self.policy.limits[kinds]):
                self.failure = 'penetration'
        mujoco.mj_forward(model, d)
        self.poses = q[:, 12:].reshape(steps, 3, 7)
        self.velocities = v[:, 12:].reshape(steps, 3, 6)
        self.gripped = (pads > 0).all(axis=1)
        self.wrench = wrench[-10:].mean(axis=0)
        self.peak_speed = np.abs(v[:, 6:12]).max()
        self.mimic = np.abs(q[:, self.gripper.qadr]-q[:, 6:7]*self.gripper.signs).max()
        if (not np.isfinite(history).all() or abs(d.time-start-steps*self.dt) > 1e-8
                or any(w.number for w in d.warning)):
            raise RuntimeError('MuJoCo numerical failure')
        if self.mimic > .001 or self.peak_speed > 1.001 or abs(v[:, :6]).max() > np.pi/6:
            self.failure = 'joint_limits'
        if not self.failure:
            self.gripper._check_state()
