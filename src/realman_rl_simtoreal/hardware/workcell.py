"""为现场运动预检构造静态臂爪碰撞体，只查询几何和运动学。"""

from math import ceil

import numpy as np

from ..robot.control.kinematics import ToolKinematics, rotation_matrix, rotation_vector
from ..common.paths import TABLETOP_CARTESIAN_REALMAN_SCENE
from ..robot.model.gripper import LINK_X, LINK_Z, MAX_WIDTH, SIGNS, width_to_angle
from ..simulation.physics.model import initialize, load_model
from ..simulation.physics.tabletop_model import TabletopModel
from .safety import MotionSafetyError


class WorkcellCollision(TabletopModel):
    """从实测装配构造无虚拟工件的工位碰撞预测，和仿真执行各自持有模型数据。"""

    def __init__(self, config):
        super().__init__(config)
        self.data = initialize(self.model)
        # 现场方块由视觉独立验收，模型中的虚拟方块移出工位。
        self.data.qpos[self.object_qadr:self.object_qadr + 2] = (10., 10.)
        self._finger_qadr = [int(self.model.joint(name).qposadr[0]) for name in SIGNS]
        self._finger_signs = np.array(list(SIGNS.values()))

    def set_jaw_width(self, width_m):
        # 实测张满可超出仿真执行器行程，静态预测按同一连杆几何放置碰撞体。
        angle = (width_to_angle(width_m) if width_m <= MAX_WIDTH else np.arctan2(LINK_X, LINK_Z)
                 + np.arcsin((width_m / 2 - LINK_X) / np.hypot(LINK_X, LINK_Z)))
        self.data.qpos[self._finger_qadr] = self._finger_signs * angle

    def segment_rejection(self, start_rad, target_rad, current_gap_m, requested_gap_m):
        """按原端点和中点采样关节段及夹距，返回首个碰撞保护原因。"""
        widths = (current_gap_m,) if requested_gap_m == current_gap_m else (
            current_gap_m, (current_gap_m + requested_gap_m) / 2, requested_gap_m)
        joints = (start_rad,) if np.array_equal(start_rad, target_rad) else (
            start_rad, (start_rad + target_rad) / 2, target_rad)
        for gap in widths:
            self.set_jaw_width(gap)
            for joint in joints:
                safe, reason = self.reference_is_safe(joint, held=False)
                if not safe:
                    return reason
        return None


def check_tcp_path(state, motion, points, *, joint_bounds_deg=None, target_rotation=None, scene=None):
    """复用已验证的 TCP 运动学，沿拟执行直线检查逆解和关节分支。"""
    if scene is None:
        model, _, _ = load_model(TABLETOP_CARTESIAN_REALMAN_SCENE)
        kin = ToolKinematics(model, tcp_site="grasp_site")
        base = model.body("base_link").pos.copy()
    else:
        kin, base = scene.kinematics, scene.base_position
    q = np.deg2rad(state.joint_deg)
    lower, upper = kin.limits.T
    if joint_bounds_deg is not None:
        physical_low, physical_high = np.deg2rad(joint_bounds_deg)
        lower, upper = np.maximum(lower, physical_low), np.minimum(upper, physical_high)
    if np.any(q < lower) or np.any(q > upper):
        raise MotionSafetyError("实际起点关节角超出预检关节范围")
    tcp = state.T_base_flange @ motion.T_flange_tcp
    orientation = tcp[:3, :3]
    p, r = kin.fk(q)
    if (np.linalg.norm(p - base - tcp[:3, 3]) > 0.001
            or not np.allclose(r, orientation, atol=0.003, rtol=0)):
        raise MotionSafetyError("部署 TCP 与用于路径预检的模型不一致")
    if scene is not None:
        safe, reason = scene.reference_is_safe(q, held=False)
        if not safe:
            raise MotionSafetyError(f"实际起点触发工位几何保护 · {reason}")
    previous = tcp[:3, 3]
    for point in points:
        target = np.asarray(point, dtype=float)
        distance = motion.require_segment(previous, target)
        segments = max(1, ceil(distance / (.0025 if scene is not None else .005)))
        if target_rotation is not None:
            turn = rotation_vector(target_rotation, orientation)
            segments = max(segments, ceil(np.linalg.norm(turn) / np.deg2rad(.5)))
        for fraction in np.linspace(0., 1., segments + 1)[1:]:
            probe = previous + fraction * (target - previous)
            wrist = orientation if target_rotation is None else rotation_matrix(fraction * turn) @ orientation
            result = kin.solve_ik(probe + base, q, wrist)
            if not result.success or np.max(abs(result.q - q)) > np.deg2rad(10.):
                raise MotionSafetyError(f"直线路径逆解失败或切换关节分支 · {probe.tolist()} · {result.reason}")
            if np.any(result.q < lower) or np.any(result.q > upper):
                raise MotionSafetyError(f"直线路径逆解超出控制器关节限位 · {probe.tolist()}")
            if scene is not None:
                safe, reason = scene.reference_is_safe(result.q, held=False)
                if not safe:
                    raise MotionSafetyError(f"直线路径触发工位几何保护 · {probe.tolist()} · {reason}")
            q = result.q
        previous = target
        if target_rotation is not None:
            orientation = target_rotation
