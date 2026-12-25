"""MuJoCo 模型、伺服物理步、指垫接触与腕部 RGB-D。"""

from pathlib import Path

import mujoco
import numpy as np

from . import DEFAULT_CALIBRATION, DEFAULT_SCENE, REALMAN_TABLETOP, TABLETOP_SCENE
from .control import LINK_X, LINK_Z, MAX_ANGLE, SIGNS, ToolKinematics, angle_to_width, rotation_vector, width_to_angle
from .vision import RgbdFrame, load_calibration

JOINTS = tuple(f"joint_{i}" for i in range(1, 7))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_model(path=DEFAULT_SCENE, *, gravity_compensation=False):
    """从场景 XML 编译模型，返回 MjModel、六轴关节 ID 和位置执行器 ID。

    启用重力补偿时在编译前配置机械臂及刚性负载。场景缺少规定的关节、执行器、
    固定基座或力矩限制时抛出 ValueError。
    """
    # 插入场景可传入已配置接触对的独立场景规格。
    if not isinstance(path, mujoco.MjSpec):
        path = str(Path(path).expanduser().resolve())
    if gravity_compensation:
        # 补偿参与编译出的执行器力矩约束，须在编译前设置关节与刚体标志。
        spec = path if isinstance(path, mujoco.MjSpec) else mujoco.MjSpec.from_file(path)

        def on_arm(body):
            while body is not None:
                if body.name == "link_1":
                    return True
                body = body.parent
            return False

        # 重力补偿覆盖机械臂及其附件，桌面与自由物体仍按原重力积分。
        for body in spec.bodies:
            if on_arm(body):
                body.gravcomp = 1
        for joint in spec.joints:
            if on_arm(joint.parent):
                joint.actgravcomp = True
        model = spec.compile()
    else:
        model = path.compile() if isinstance(path, mujoco.MjSpec) else mujoco.MjModel.from_xml_path(path)
    require(
        model.nq >= 6 and model.nv >= 6 and model.nu >= 6 and model.njnt >= 6,
        "Expected six named arm hinges and their actuators",
    )
    joint_ids = np.array([model.joint(name).id for name in JOINTS])
    actuator_ids = np.array([model.actuator(f"position_{i}").id for i in range(1, 7)])
    for joint_id, actuator_id in zip(joint_ids, actuator_ids):
        require(model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_HINGE, "Expected a hinge joint")
        require(
            model.actuator_trntype[actuator_id] == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[actuator_id, 0] == joint_id,
            "Wrong joint/actuator mapping",
        )
        require(np.array_equal(model.actuator_gear[actuator_id], [1, 0, 0, 0, 0, 0]), "Expected direct-drive gear=1")
        require(
            model.jnt_limited[joint_id]
            and model.actuator_ctrllimited[actuator_id]
            and model.actuator_forcelimited[actuator_id],
            "Position and force limits are required",
        )
        require(model.jnt_actfrclimited[joint_id], "Joint total-drive torque limit is required")
        require(
            np.allclose(model.jnt_range[joint_id], model.actuator_ctrlrange[actuator_id]),
            "Control/joint limits differ",
        )
    base = model.body("base_link").id
    require(
        model.body_parentid[base] == 0 and model.body_jntnum[base] == 0 and model.body_weldid[base] == 0,
        "Base must be rigidly fixed to world",
    )
    # 纯本体没有相机。带腕部 RGB-D 的场景须把光学坐标系刚性接到法兰。
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_rgb")
    if camera >= 0:
        require(
            model.body_weldid[model.cam_bodyid[camera]] == model.body_weldid[model.body("link_6").id],
            "Wrist camera must be rigidly attached to link_6",
        )
    require(np.allclose(model.opt.gravity, [0, 0, -9.81]), "Expected Earth gravity")
    require(not int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_CONTACT), "Contact detection disabled")
    return model, joint_ids, actuator_ids


def initialize(model):
    """创建独立的 MjData，恢复 home 关键帧并刷新派生状态。"""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


def validate_target(model, joint_ids, home, target, *, max_home_delta=np.deg2rad(5)):
    """校验六轴目标角度（rad）、home 附近的允许幅度及模型关节限位。"""
    target = np.asarray(target, dtype=float)
    require(target.shape == (6,) and np.isfinite(target).all(), "Target must contain six finite angles")
    require(np.isfinite(max_home_delta) and max_home_delta > 0, "Invalid home joint envelope")
    require(
        np.max(np.abs(target - home)) <= max_home_delta + 1e-12,
        f"Demo targets must stay within {np.rad2deg(max_home_delta):g} degrees of home",
    )
    ranges = model.jnt_range[joint_ids]
    require(np.all(target > ranges[:, 0]) and np.all(target < ranges[:, 1]), "Target violates joint limits")
    return target


class ForceMonitor:
    """核对伺服、重力补偿和关节总驱动力矩通道，累积每轴峰值（N·m）。"""

    def __init__(self, model, joint_ids, actuator_ids):
        self.model, self.jids, self.aids = model, joint_ids, actuator_ids
        self.vadr = model.jnt_dofadr[joint_ids]
        require(np.all(model.jnt_actfrclimited[joint_ids]), "Joint total-drive limits must be active")
        if np.any(model.body_gravcomp):
            require(
                model.ngravcomp > 0 and np.all(model.jnt_actgravcomp[joint_ids]),
                "Gravity compensation must be compiled and routed through joint actuator limits",
            )
        self.limits = model.jnt_actfrcrange[joint_ids].copy()
        self.steps, self.saturated_steps = 0, 0
        self.peak_total = np.zeros(6)
        self.peak_servo = np.zeros(6)
        self.peak_gravity = np.zeros(6)
        self.peak_speed = np.zeros(6)

    def observe(self, data):
        total = data.qfrc_actuator[self.vadr]
        servo = data.actuator_force[self.aids]  # This model has one gear=1 servo per hinge.
        gc = data.qfrc_gravcomp[self.vadr]
        routed_gc = np.where(self.model.jnt_actgravcomp[self.jids], gc, 0)
        requested = servo + routed_gc
        expected = np.clip(requested, self.limits[:, 0], self.limits[:, 1])
        require(np.isfinite(np.concatenate([total, servo, gc, data.qfrc_passive])).all(), "Non-finite force channel")
        require(
            np.all(total >= self.limits[:, 0] - 1e-9) and np.all(total <= self.limits[:, 1] + 1e-9),
            "Total joint drive exceeds torque limits",
        )
        require(np.allclose(total, expected, rtol=0, atol=1e-9), "Unexpected drive composition or gravity routing")
        # Physical damping remains passive; gravity compensation must not bypass
        # motor limits as passive force or externally applied force.
        passive_mechanical = data.qfrc_damper + data.qfrc_spring + data.qfrc_fluid
        require(
            np.allclose(data.qfrc_passive, passive_mechanical, rtol=0, atol=1e-9),
            "Unexpected passive force (possible gravity compensation bypass)",
        )
        require(
            not np.any(data.qfrc_applied) and not np.any(data.xfrc_applied), "External force injection is not allowed"
        )
        self.steps += 1
        self.saturated_steps += int(np.max(np.abs(requested - total)) > 1e-9)
        self.peak_total = np.maximum(self.peak_total, np.abs(total))
        self.peak_servo = np.maximum(self.peak_servo, np.abs(servo))
        self.peak_gravity = np.maximum(self.peak_gravity, np.abs(gc))
        self.peak_speed = np.maximum(self.peak_speed, np.abs(data.qvel[self.vadr]))

    def summary(self):
        return dict(
            steps=self.steps,
            saturated_steps=self.saturated_steps,
            joint_total_limits_nm=self.limits.tolist(),
            peak_total_drive_nm=self.peak_total.tolist(),
            peak_servo_generated_nm=self.peak_servo.tolist(),
            peak_raw_gravity_compensation_nm=self.peak_gravity.tolist(),
            peak_speed_deg_s=np.rad2deg(self.peak_speed).tolist(),
        )


class ControlCycleError(ValueError):
    """固定周期提前中止，reason 为结束原因，summary 记录已执行的步数与命令。"""

    def __init__(self, reason, message, summary):
        super().__init__(message)
        self.reason = reason
        self.summary = summary


def advance_synchronized_cycle(
    model,
    data,
    joint_ids,
    actuator_ids,
    target,
    gripper,
    *,
    physics_steps=25,
    step_observer=None,
    max_home_delta=np.deg2rad(5),
):
    """在同一份 MjData 中同步更新六轴目标（rad）和夹爪参考值。

    每个物理步只积分一次，周期为 physics_steps × model.opt.timestep（秒）。
    step_observer 读取该步的接触力缓存，随后才刷新派生状态。
    """
    require(gripper.model is model and gripper.data is data, 'Controllers must share model/data')
    require(
        gripper.arm_monitor is not None
        and np.array_equal(joint_ids, gripper.arm_monitor.jids)
        and np.array_equal(actuator_ids, gripper.arm_monitor.aids),
        'Wrong arm mapping',
    )
    require(
        isinstance(physics_steps, (int, np.integer)) and not isinstance(physics_steps, bool) and physics_steps > 0,
        'physics_steps must be a positive integer',
    )
    home = model.key_qpos[model.key('home').id, model.jnt_qposadr[joint_ids]]
    target = validate_target(model, joint_ids, home, target, max_home_delta=max_home_delta)
    start = data.ctrl[actuator_ids].copy()
    validate_target(model, joint_ids, home, start, max_home_delta=max_home_delta)
    command = start + np.clip(target - start, -np.deg2rad(0.5), np.deg2rad(0.5))
    initial_time = float(data.time)
    gripper._check_state()
    for index in range(physics_steps):
        alpha = (index + 1) / physics_steps
        alpha = alpha * alpha * (3 - 2 * alpha)
        data.ctrl[actuator_ids] = start + alpha * (command - start)
        gripper.update_control()
        mujoco.mj_step(model, data)
        gripper.observe_step()
        require(
            abs(data.time - (initial_time + (index + 1) * model.opt.timestep)) < 1e-8,
            'Simulation time reset unexpectedly',
        )
        if step_observer is not None:
            step_observer(data)
        mujoco.mj_forward(model, data)
        gripper._check_state()
    return dict(
        physics_steps=physics_steps,
        simulated_elapsed_s=float(data.time) - initial_time,
        commanded_joint_target_rad=command.tolist(),
    )


def advance_control_cycle(
    model,
    data,
    joint_ids,
    actuator_ids,
    target,
    *,
    physics_steps=25,
    max_joint_delta=np.deg2rad(0.5),
    max_joint_speed=np.deg2rad(30),
):
    """推进一个位置伺服周期并返回执行摘要。

    target 和 max_joint_delta 单位为 rad，max_joint_speed 单位为 rad/s。
    合法目标相对上一周期的 ctrl 限速，实际关节状态由积分更新。
    遇到碰撞、数值或执行器异常时抛出 ControlCycleError，保留已执行步数。
    """
    require(
        isinstance(physics_steps, (int, np.integer)) and not isinstance(physics_steps, bool) and physics_steps > 0,
        "physics_steps must be a positive integer",
    )
    require(np.isfinite(max_joint_delta) and max_joint_delta > 0, "Invalid joint command rate bound")
    require(np.isfinite(max_joint_speed) and max_joint_speed > 0, "Invalid joint speed bound")
    qadr, vadr = model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]
    limits = model.jnt_range[joint_ids]
    target = np.asarray(target, dtype=float)
    valid_target = target.shape == (6,) and np.isfinite(target).all()
    start = data.ctrl[actuator_ids].copy()
    monitor = ForceMonitor(model, joint_ids, actuator_ids)
    taken, contacts, min_distance = 0, 0, 0.0
    initial_time = float(data.time)
    command = start.copy()

    def summary():
        return dict(
            physics_steps=taken,
            simulated_elapsed_s=float(data.time) - initial_time,
            requested_joint_target_rad=target.tolist() if valid_target else None,
            commanded_joint_target_rad=command.tolist(),
            command_rate_limited=bool(valid_target and np.any(np.abs(command - target) > 1e-12)),
            max_contacts=contacts,
            min_contact_distance_m=min_distance,
            forces=monitor.summary(),
        )

    def fail(reason, message):
        raise ControlCycleError(reason, message, summary())

    def check_state():
        nonlocal contacts, min_distance
        for name in ("qpos", "qvel", "qacc", "ctrl", "xpos", "site_xpos", "qfrc_actuator", "actuator_force"):
            if not np.isfinite(getattr(data, name)).all():
                fail("numerical_failure", f"Non-finite {name}")
        if not np.isfinite(data.time) or any(warning.number for warning in data.warning):
            fail("numerical_failure", "MuJoCo numerical warning or invalid simulation time")
        q = data.qpos[qadr]
        if np.any(q < limits[:, 0] - 1e-4) or np.any(q > limits[:, 1] + 1e-4):
            fail("joint_limit", "Actual joint position exceeded the model limit tolerance")
        if np.any(np.abs(data.qvel[vadr]) > max_joint_speed):
            fail("velocity_limit", "Actual joint speed exceeded the experimental speed limit")
        contacts = max(contacts, data.ncon)
        for contact in data.contact:
            if not np.isfinite(contact.dist):
                fail("numerical_failure", "Non-finite contact distance")
            min_distance = min(min_distance, float(contact.dist))
            if contact.dist < -0.0001:
                names = [model.geom(int(i)).name for i in contact.geom]
                fail("collision", f"Unexpected collision {names}: distance={contact.dist:.6g} m")
        if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
            fail("drive_failure", "External force injection is not allowed")

    if target.shape != (6,) or not np.isfinite(target).all():
        fail("joint_limit", "Expected six finite joint target angles")
    if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
        fail("joint_limit", "Joint target outside position limits")
    if not np.isfinite(start).all() or np.any(start < limits[:, 0]) or np.any(start > limits[:, 1]):
        fail("joint_limit", "Previous control reference is invalid")
    # 验收目标合法后再限速。同步模式用同一比例缩放各轴，保持增量方向。
    delta = target - start
    command = start + delta * min(1.0, max_joint_delta / max(float(np.abs(delta).max()), 1e-30))
    check_state()
    try:
        for step in range(physics_steps):
            alpha = (step + 1) / physics_steps
            alpha = alpha * alpha * (3 - 2 * alpha)
            data.ctrl[actuator_ids] = start + alpha * (command - start)
            mujoco.mj_step(model, data)
            taken += 1
            check_state()
            try:
                monitor.observe(data)
            except ValueError as exc:
                fail("drive_failure", str(exc))
            if abs(data.time - (initial_time + taken * model.opt.timestep)) > 1e-8:
                fail("numerical_failure", "Simulation time reset unexpectedly")
            mujoco.mj_forward(model, data)
            check_state()
    except mujoco.FatalError as exc:
        fail("numerical_failure", str(exc))
    return summary()


def check_motion(
    model, data, joint_ids, actuator_ids, kin, result, target, *, max_translation, max_home_delta=np.deg2rad(5)
):
    """在独立计算数据中预检 IK、关节限位和插值碰撞。

    target 为世界系位置（m），result.q 为 rad。返回目标 FK 位置、旋转和路径最大姿态偏差（rad）。
    """
    require(result.success and result.q is not None, f"IK failed; no motion: {result.reason}")
    target = np.asarray(target, dtype=float)
    require(target.shape == (3,) and np.isfinite(target).all(), "Expected a finite XYZ target")
    require(np.isfinite(max_translation) and max_translation > 0, "Invalid translation envelope")
    require(
        np.linalg.norm(target - kin.home_position) <= max_translation + 1e-12,
        f"Demo translation exceeds {1000 * max_translation:g} mm from home",
    )
    q = validate_target(model, joint_ids, kin.home_q, result.q, max_home_delta=max_home_delta)
    theoretical_position, theoretical_rotation = kin.fk(q)
    require(
        np.linalg.norm(theoretical_position - target) <= 1e-5
        and np.linalg.norm(rotation_vector(kin.home_rotation, theoretical_rotation)) <= 1e-4,
        "IK result does not satisfy the requested fixed-orientation pose",
    )
    # 在独立数据中离散抽检关节插值，执行时仍需检查真实积分后的碰撞。
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos  # Preserve accessory configuration in combined models.
    start = data.qpos[kin.qadr].copy()
    max_rotation_drift = 0.0
    samples = max(51, int(np.ceil(np.max(np.abs(q - start)) / np.deg2rad(1))) + 1)
    for alpha in np.linspace(0, 1, samples):
        angles = start + alpha * (q - start)
        probe.qpos[kin.qadr] = angles
        mujoco.mj_forward(model, probe)
        for contact in probe.contact:
            require(contact.dist >= -0.0001, "Joint interpolation has an unexpected collision")
        _, rotation = kin.fk(angles)
        max_rotation_drift = max(
            max_rotation_drift, float(np.linalg.norm(rotation_vector(kin.home_rotation, rotation)))
        )
    return theoretical_position, theoretical_rotation, max_rotation_drift


class Gripper:
    """用共享的 model、data 控制单个 eg2_position 执行器。

    reference_speed 为主关节参考变化上限（rad/s），contact_policy 可注入场景接触判据。
    set_width 修改目标，get_width 读取实际夹指间距。step 推进整套共享物理状态。
    """

    def __init__(self, model, data, *, contact_policy=None, reference_speed=0.5):
        self.model, self.data = model, data
        require(
            np.isfinite(reference_speed) and 0 < reference_speed <= 0.5,
            'Gripper reference_speed must be in (0, .5] rad/s',
        )
        self.reference_speed = float(reference_speed)
        # Opt-in, scene-specific contact classification; the empty-gripper
        # default retains its original strict 0.1mm collision check.
        self.contact_policy = contact_policy
        self.joint_ids = np.array([model.joint(name).id for name in SIGNS])
        self.qadr = model.jnt_qposadr[self.joint_ids]
        self.vadr = model.jnt_dofadr[self.joint_ids]
        self.signs = np.array(list(SIGNS.values()))
        self.primary = model.joint('4C2_Joint1').id
        self.actuator_id = model.actuator('eg2_position').id
        self.base = model.body('4C2_baselink').id
        self.left, self.right = model.site('eg2_left_pad').id, model.site('eg2_right_pad').id
        require(
            np.all(model.jnt_type[self.joint_ids] == mujoco.mjtJoint.mjJNT_HINGE)
            and np.all(model.jnt_limited[self.joint_ids]),
            'Expected six limited gripper hinges',
        )
        self.equality_ids = []
        for joint_id, sign in zip(self.joint_ids, self.signs):
            expected = [0, MAX_ANGLE] if sign == 1 else [-MAX_ANGLE, 0]
            require(np.array_equal(model.jnt_range[joint_id], expected), 'Unexpected gripper limits')
            if joint_id != self.primary:
                matching = [
                    i
                    for i in range(model.neq)
                    if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
                    and model.eq_obj1id[i] == joint_id
                    and model.eq_obj2id[i] == self.primary
                    and np.array_equal(model.eq_data[i, :5], [0, sign, 0, 0, 0])
                    and model.eq_active0[i]
                ]
                require(len(matching) == 1, 'Missing or ambiguous gripper mimic constraint')
                self.equality_ids.append(matching[0])
        aid = self.actuator_id
        require(
            model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[aid, 0] == self.primary
            and np.array_equal(model.actuator_gear[aid], [1, 0, 0, 0, 0, 0]),
            'Wrong gripper actuator mapping',
        )
        require(
            model.actuator_ctrllimited[aid]
            and model.actuator_forcelimited[aid]
            and model.jnt_actfrclimited[self.primary],
            'Gripper limits must be active',
        )
        if np.any(model.body_gravcomp):
            require(
                model.ngravcomp > 0 and np.all(model.jnt_actgravcomp[self.joint_ids]),
                'Gripper gravity compensation must be compiled and routed to actuator limits',
            )
        self._probe = mujoco.MjData(model)
        self._target_angle = float(data.ctrl[aid])
        self.target_width = angle_to_width(self._target_angle)
        self.arm_monitor = None
        if all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0 for name in JOINTS):
            jids = np.array([model.joint(name).id for name in JOINTS])
            aids = np.array([model.actuator(f'position_{i}').id for i in range(1, 7)])
            self.arm_monitor = ForceMonitor(model, jids, aids)
            ancestor = self.base
            while ancestor and model.body(ancestor).name != 'link_6':
                require(model.body_jntnum[ancestor] == 0, 'Gripper base must be rigidly attached')
                ancestor = int(model.body_parentid[ancestor])
            require(ancestor != 0, 'Gripper base must descend from link_6')
        self.steps = 0
        self.peak_drive = 0.0
        self.peak_speed = 0.0
        self.max_mimic_error = 0.0
        self.min_contact_distance = 0.0

    def set_width(self, width_m):
        """设置目标开口（m），后续物理步按参考速度靠近该命令。"""
        self._target_angle = width_to_angle(width_m)
        self.target_width = float(width_m)

    def pad_positions(self):
        """Read actual pad sites using independent calculation data (no live cache writes)."""
        require(np.isfinite(self.data.qpos).all(), 'Non-finite gripper calculation state')
        self._probe.qpos[:] = self.data.qpos
        mujoco.mj_kinematics(self.model, self._probe)
        return self._probe.site_xpos[self.left].copy(), self._probe.site_xpos[self.right].copy()

    def get_width(self):
        """用左右指垫位姿沿夹持轴投影，返回实际有符号开口（m）。"""
        left, right = self.pad_positions()
        axis = self._probe.xmat[self.base].reshape(3, 3)[:, 0]
        return float((right - left) @ axis)  # Signed gap; tiny contact compression is reported.

    def get_velocity(self):
        """以主关节角速度乘开口几何的导数，得到开口变化率（m/s）。"""
        angle = float(self.data.qpos[self.qadr[0]])
        return 2 * (LINK_X * np.sin(angle) + LINK_Z * np.cos(angle)) * self.data.qvel[self.vadr[0]]

    def _check_state(self):
        m, d = self.model, self.data
        require(np.all(d.eq_active[self.equality_ids]), 'Gripper mimic constraints must remain active')
        for name in ('qpos', 'qvel', 'qacc', 'ctrl', 'qfrc_actuator', 'actuator_force', 'site_xpos'):
            require(np.isfinite(getattr(d, name)).all(), f'Non-finite {name}')
        require(np.isfinite(d.time) and not any(w.number for w in d.warning), 'MuJoCo numerical warning/time failure')
        require(not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied), 'External force injection is not allowed')
        if self.arm_monitor is not None:
            arm_q = d.qpos[m.jnt_qposadr[self.arm_monitor.jids]]
            arm_limits = m.jnt_range[self.arm_monitor.jids]
            require(
                np.all(arm_q >= arm_limits[:, 0] - 1e-4) and np.all(arm_q <= arm_limits[:, 1] + 1e-4),
                'Arm position limit exceeded',
            )
            require(np.max(np.abs(d.qvel[self.arm_monitor.vadr])) <= np.deg2rad(30), 'Arm speed limit exceeded')
        q = d.qpos[self.qadr]
        ranges = m.jnt_range[self.joint_ids]
        require(
            np.all(q >= ranges[:, 0] - 1e-4) and np.all(q <= ranges[:, 1] + 1e-4), 'Gripper position limit exceeded'
        )
        speed = float(np.max(np.abs(d.qvel[self.vadr])))
        self.peak_speed = max(self.peak_speed, speed)
        require(speed <= 1.001, 'Gripper speed exceeds the upstream 1 rad/s bound')
        error = float(np.max(np.abs(q - self.signs * q[0])))
        self.max_mimic_error = max(self.max_mimic_error, error)
        require(error <= 0.001, 'Gripper mimic constraint drift exceeds .001 rad')
        if d.ncon:
            distances = d.contact.dist
            self.min_contact_distance = min(self.min_contact_distance, float(distances.min()))
            if self.contact_policy is None:
                bad = np.flatnonzero(~np.isfinite(distances) | (distances < -0.0001))
                if len(bad):
                    contact = d.contact[int(bad[0])]
                    raise ValueError(
                        f'Unexpected collision: {tuple(m.geom(int(i)).name for i in contact.geom)}, {contact.dist:.6g}m'
                    )
        if self.contact_policy is not None:
            self.contact_policy.check(d)

    def update_control(self):
        """Update only the gripper reference; do not integrate physical time."""
        m, d, aid = self.model, self.data, self.actuator_id
        current = float(d.ctrl[aid])
        require(np.isfinite(current) and 0 <= current <= MAX_ANGLE, 'Invalid gripper control reference')
        maximum = self.reference_speed * m.opt.timestep
        d.ctrl[aid] = current + np.clip(self._target_angle - current, -maximum, maximum)

    def observe_step(self):
        """Audit one completed mj_step BEFORE anyone refreshes its force cache."""
        m, d, aid = self.model, self.data, self.actuator_id
        if self.arm_monitor is not None:
            self.arm_monitor.observe(d)
        else:
            require(
                np.allclose(d.qfrc_passive, d.qfrc_damper + d.qfrc_spring + d.qfrc_fluid, rtol=0, atol=1e-9),
                'Unexpected passive force bypass',
            )
        self._check_state()
        total = d.qfrc_actuator[m.jnt_dofadr[self.primary]]
        limits = m.jnt_actfrcrange[self.primary]
        gravity = d.qfrc_gravcomp[m.jnt_dofadr[self.primary]] if m.jnt_actgravcomp[self.primary] else 0
        expected = np.clip(d.actuator_force[aid] + gravity, *limits)
        require(
            limits[0] - 1e-9 <= total <= limits[1] + 1e-9 and abs(total - expected) < 1e-9,
            'Gripper total drive composition/limit failure',
        )
        followers = self.joint_ids[self.joint_ids != self.primary]
        vadr = m.jnt_dofadr[followers]
        routed = np.where(m.jnt_actgravcomp[followers], d.qfrc_gravcomp[vadr], 0)
        require(
            np.all(m.jnt_actfrclimited[followers])
            and np.allclose(
                d.qfrc_actuator[vadr],
                np.clip(routed, m.jnt_actfrcrange[followers, 0], m.jnt_actfrcrange[followers, 1]),
                rtol=0,
                atol=1e-9,
            ),
            'Gripper follower total drive composition/limit failure',
        )
        self.peak_drive = max(self.peak_drive, abs(float(total)))
        self.steps += 1


OPTICAL_TO_MUJOCO = np.diag([1.0, -1.0, -1.0])


def intrinsic_matrix(model, camera_id, width, height):
    """把 MJCF 传感器单位和主点偏移换成实际输出的 OpenCV 像素内参。"""
    sensor = model.cam_sensorsize[camera_id]
    if not np.all(sensor > 0):
        f = height / (2 * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2))
        return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])
    fx, fy, px, py = model.cam_intrinsic[camera_id]
    sx, sy = np.array([width, height], dtype=float) / sensor
    return np.array([[fx * sx, 0, (width - 1) / 2 - px * sx], [0, fy * sy, (height - 1) / 2 - py * sy], [0, 0, 1.0]])


class MujocoRgbdCamera:
    """从 robot 的腕部相机按 width、height（像素）渲染 RGB-D。

    intrinsics 为像素内参，frame 为最新采样。capture 返回包含相机到基座变换的帧，
    close 释放惰性创建的渲染器。
    """

    def __init__(self, robot, *, width=640, height=480, depth_unit_m=None):
        self.robot = robot
        self.width = width
        self.height = height
        self.renderer = None
        if depth_unit_m is not None and (not np.isfinite(depth_unit_m) or depth_unit_m <= 0):
            raise ValueError('Depth quantization requires a finite positive unit in metres')
        self.depth_unit_m = depth_unit_m
        self.camera_id = robot.model.camera('wrist_rgb').id
        self.base_id = robot.model.body('base_link').id
        self.options = mujoco.MjvOption()
        # The CAD has duplicate visual/collision meshes. Draw the collision
        # mesh copy plus the actual table/cube, retaining physical occlusion.
        self.options.geomgroup[1] = 0
        self.intrinsics = intrinsic_matrix(robot.model, self.camera_id, width, height)
        self.frame = None

    def base_pose(self):
        """返回机械臂基座在世界系的位置（m）及基座到世界系的旋转矩阵。"""
        data = self.robot.data
        return data.xpos[self.base_id].copy(), data.xmat[self.base_id].reshape(3, 3).copy()

    def capture(self):
        """采集 RGB、深度（m）、内参、相机到基座位姿和仿真时间戳（秒）。"""
        robot = self.robot
        if self.renderer is None:
            robot.model.vis.global_.offwidth = max(robot.model.vis.global_.offwidth, self.width)
            robot.model.vis.global_.offheight = max(robot.model.vis.global_.offheight, self.height)
            self.renderer = mujoco.Renderer(robot.model, height=self.height, width=self.width)
        self.renderer.update_scene(robot.data, camera='wrist_rgb', scene_option=self.options)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()
        if self.depth_unit_m is not None:
            # 只模拟 D435 Z16 的深度分辨率，保留缺测值。噪声及彩色对齐误差另行评估。
            valid = np.isfinite(depth) & (depth > 0)
            depth[valid] = np.rint(depth[valid] / self.depth_unit_m) * self.depth_unit_m
        position, rotation = self.base_pose()
        # OpenCV 光学系向右、向下、向前。翻转 MuJoCo 的 Y/Z 轴后，再从世界系变换到机器人基座系。
        camera_rotation = robot.data.cam_xmat[self.camera_id].reshape(3, 3) @ OPTICAL_TO_MUJOCO
        transform = np.eye(4)
        transform[:3, :3] = rotation.T @ camera_rotation
        transform[:3, 3] = rotation.T @ (robot.data.cam_xpos[self.camera_id] - position)
        self.frame = RgbdFrame(rgb, depth, self.intrinsics.copy(), transform, float(robot.data.time))
        return self.frame

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


PAD_PENETRATION = 0.0003  # 1.5% of the 20mm test cube, allowed contacts only
SUPPORT_PENETRATION = 0.0002
UNEXPECTED_PENETRATION = 0.0001  # unchanged empty-gripper threshold


class ContactPolicy:
    """根据模型中目标、夹指和桌面几何体建立接触分类及穿透限值。

    classify 返回几何体对的类别，check 校验速度及接触状态。
    """

    def __init__(self, model):
        self.model = model
        self.target = model.geom('target_box').id
        self.support = model.geom('support_top').id
        self.pads = {}
        for index in range(model.ngeom):
            name = model.geom(index).name or ''
            for side in ('left', 'right'):
                if name.startswith(side + '_pad_'):
                    self.pads[index] = side
        self.object_dof = int(model.joint('target_free').dofadr[0])
        self._limits = np.full((model.ngeom, model.ngeom), UNEXPECTED_PENETRATION)
        for pad in self.pads:
            self._limits[self.target, pad] = self._limits[pad, self.target] = PAD_PENETRATION
        self._limits[self.target, self.support] = self._limits[self.support, self.target] = SUPPORT_PENETRATION

    def classify(self, geom1, geom2):
        pair = {int(geom1), int(geom2)}
        if self.target in pair:
            other = geom2 if geom1 == self.target else geom1
            if other in self.pads:
                return self.pads[other] + '_pad_target'
            if other == self.support:
                return 'target_support'
        if self.support in pair:
            return 'robot_support'
        if self.target in pair:
            return 'target_other'
        return 'robot_internal_or_other'

    def check(self, data):
        """对当前 MjData 检查物体速度、接触数据及穿透深度（m），异常时抛出 ValueError。"""
        v = data.qvel[self.object_dof : self.object_dof + 6]
        require(
            np.isfinite(v).all() and np.linalg.norm(v[:3]) <= 1 and np.linalg.norm(v[3:]) <= 30,
            'Dynamic object velocity/numerical safety limit',
        )

        # Native MuJoCo contact views: batch the same finite/penetration
        # checks instead of formatting an error for every valid contact.
        require(
            np.isfinite(data.contact.pos).all() and np.isfinite(data.contact.frame).all(),
            'Non-finite contact geometry',
        )
        pairs = data.contact.geom
        limits = self._limits[pairs[:, 0], pairs[:, 1]]
        distances = data.contact.dist
        bad = np.flatnonzero(~np.isfinite(distances) | (distances < -limits))
        if not len(bad):
            return
        contact = data.contact[int(bad[0])]
        category = self.classify(*contact.geom)
        limit = float(limits[int(bad[0])])
        raise ValueError(
            f'{category}: penetration {contact.dist:.9g}m exceeds {limit:g}m; '
            f'{tuple(self.model.geom(int(g)).name for g in contact.geom)}'
        )


class TabletopModel:
    """加载 MuJoCo 装配，提供 FK、IK 和显式的静态碰撞检查。"""

    def __init__(self, config):
        self.config = config
        self.scene_path = TABLETOP_SCENE
        self.model, self.joint_ids, self.actuator_ids = load_model(self.scene_path, gravity_compensation=True)
        self.model.opt.timestep = self.config.physics_timestep
        self._configure_camera()
        self._configure_transfer_jaws()
        self.kinematics = ToolKinematics(self.model, tcp_site="grasp_site")
        self.contact_policy = ContactPolicy(self.model)
        self.object_qadr = int(self.model.joint('target_free').qposadr[0])
        self.object_vadr = int(self.model.joint('target_free').dofadr[0])
        self.object_body = self.model.body('target_object').id
        self.cube_half_edge = float(self.model.geom('target_box').size[2])
        self.table_height = float(
            self.model.body_pos[self.model.body('support').id, 2]
            + self.model.geom_size[self.model.geom('support_top').id, 2]
        )
        self.base_position = self.model.body_pos[self.model.body('base_link').id].copy()
        self._probe = mujoco.MjData(self.model)

    def _configure_camera(self):
        camera = self.model.camera('wrist_rgb').id
        calibrated = load_calibration(DEFAULT_CALIBRATION)
        expected_tcp = np.eye(4)
        expected_tcp[2, 3] = REALMAN_TABLETOP.flange_tcp_m
        if (
            calibrated.camera_parent != "tcp"
            or calibrated.camera_serial != REALMAN_TABLETOP.camera_serial
            or not np.allclose(calibrated.T_flange_tcp, expected_tcp, atol=1e-7, rtol=0)
        ):
            raise ValueError("手眼标定与腕部 D435 和 Grip_plus TCP 不匹配")
        # 世界系已对齐 Base，仿真不重复施加现场水平校正。
        flange_color = calibrated.camera_to_flange()
        body = self.model.body('camera_link').id
        self.model.body_pos[body] = flange_color[:3, 3]
        mujoco.mju_mat2Quat(self.model.body_quat[body], (flange_color[:3, :3] @ OPTICAL_TO_MUJOCO).ravel())
        self.model.cam_quat[camera] = [1, 0, 0, 0]

    def _configure_transfer_jaws(self):
        # CAD 的闭合轴是 X，实机为 Grip_plus Y。旋转整棵夹爪子树，反向旋转 TCP site 保留工具坐标轴。
        half = np.sqrt(0.5)
        self.model.body('4C2_baselink').quat[:] = [half, 0.0, 0.0, half]
        self.model.site('grasp_site').quat[:] = [half, 0.0, 0.0, -half]
        mujoco.mj_setConst(self.model, mujoco.MjData(self.model))

    rotation_error = staticmethod(rotation_vector)

    def reference_is_safe(self, target, *, held):
        """在独立探针数据上核对六轴角度与几何接触，不推进物理时间。"""
        q = np.asarray(target)
        limits = self.kinematics.limits
        if q.shape != (6,) or not np.isfinite(q).all() or np.any(q <= limits[:, 0]) or np.any(q >= limits[:, 1]):
            return False, 'joint_limit'
        self._probe.qpos[:] = self.data.qpos
        self._probe.qpos[self.kinematics.qadr] = q
        mujoco.mj_forward(self.model, self._probe)
        for contact in self._probe.contact:
            category = self.contact_policy.classify(*contact.geom)
            if held and category.endswith('_pad_target'):
                continue
            limit = (
                PAD_PENETRATION
                if category.endswith('_pad_target')
                else SUPPORT_PENETRATION if category == 'target_support' else UNEXPECTED_PENETRATION
            )
            if not np.isfinite(contact.dist) or contact.dist < -limit:
                return False, category
        return True, None

    def path_is_safe(self, start, end):
        samples = max(51, int(np.ceil(np.max(abs(end - start)) / self.config.joint_step)) + 1)
        return all(
            self.reference_is_safe(start + alpha * (end - start), held=False)[0]
            for alpha in np.linspace(0, 1, samples)
        )
