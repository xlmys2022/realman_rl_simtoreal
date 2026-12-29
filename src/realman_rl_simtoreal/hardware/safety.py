"""工位限界、速度保护与装配碰撞预测。"""

from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from . import HardwareError, HardwareTimeout
from .. import INSERTION_SCENE
from ..control import ToolKinematics, rotation_vector, LINK_X, LINK_Z, MAX_WIDTH, SIGNS, validate_transform, width_to_angle
from ..insertion import bottom_clearances
from ..simulation import TabletopModel, initialize


class MotionSafetyError(HardwareError):
    """运动安全检查拦截或停止。"""


class MotionSpeedMonitor:
    """用控制器查询窗口估算真实位移率，降低回包抖动引起的尖峰。"""

    window_s = 0.12

    def __init__(self, linear_limit_m_s, joint_limit_deg_s):
        self.linear_limit_m_s = linear_limit_m_s
        self.joint_limit_deg_s = joint_limit_deg_s
        self.linear_speed_m_s = self.span_s = 0.
        self._samples = deque()

    def observe(self, state, tcp):
        if self._samples and (
            state.request_start_s < self._samples[-1][0].request_end_s
            or state.timestamp_s <= self._samples[-1][0].timestamp_s
        ):
            raise HardwareTimeout('机械臂回读时间倒序')
        while len(self._samples) > 1 and state.request_end_s - self._samples[1][0].request_start_s >= self.window_s:
            self._samples.popleft()
        if self._samples:
            anchor, anchor_tcp = self._samples[0]
            span = max(self.window_s, state.request_end_s - anchor.request_start_s)
            tcp_travel = np.linalg.norm(tcp - anchor_tcp)
            self.span_s = span
            self.linear_speed_m_s = float(tcp_travel / span)
            if tcp_travel > self.linear_limit_m_s * span + 0.0001:
                raise MotionSafetyError(
                    f'实测 TCP 线速度超出现场限值 · {self.linear_speed_m_s * 1000:.2f}/'
                    f'{self.linear_limit_m_s * 1000:g} mm/s · {span*1000:.1f} ms 内 {tcp_travel*1000:.3f} mm'
                )
            travel = abs(state.joint_deg - anchor.joint_deg)
            axes = np.flatnonzero(travel > self.joint_limit_deg_s * span + 0.03)
            if axes.size:
                axis = axes[0]
                limit = np.broadcast_to(self.joint_limit_deg_s, travel.shape)[axis]
                raise MotionSafetyError(f'实测关节 J{axis + 1} 速度超限 · {travel[axis] / span:.2f}/{limit:g}°/s')
        self._samples.append((state, tcp))


@dataclass(frozen=True)
class MotionLimits:
    """显式提供基座系 TCP 工作空间、速度、单次位移、时限及实测 TCP。"""

    workspace_min_m: tuple[float, float, float]
    workspace_max_m: tuple[float, float, float]
    T_flange_tcp: np.ndarray
    max_speed_pct: int
    max_linear_speed_m_s: float
    max_step_m: float
    completion_timeout_s: float
    max_path_error_m: float = 0.002

    def __post_init__(self):
        low = np.asarray(self.workspace_min_m, dtype=float)
        high = np.asarray(self.workspace_max_m, dtype=float)
        if low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all() or np.any(low >= high):
            raise ValueError("工作空间需要三轴有限且有序的基座系边界（m）")
        if type(self.max_speed_pct) is not int or not 1 <= self.max_speed_pct <= 100:
            raise ValueError("max_speed_pct 必须为 1–100 的整数")
        for name in ("max_linear_speed_m_s", "max_step_m", "completion_timeout_s", "max_path_error_m"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为有限正数")
        object.__setattr__(self, "workspace_min_m", tuple(low))
        object.__setattr__(self, "workspace_max_m", tuple(high))
        object.__setattr__(self, "T_flange_tcp", validate_transform(self.T_flange_tcp, "T_flange_tcp"))

    def require_in_workspace(self, position_m, label):
        xyz = np.array(position_m, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise MotionSafetyError(f"{label} 必须为有限的基座系 XYZ（m）")
        if np.any(xyz < self.workspace_min_m) or np.any(xyz > self.workspace_max_m):
            raise MotionSafetyError(f"{label} 超出 TCP 工作空间 · {xyz.tolist()}")
        return xyz

    def require_speed(self, speed_pct, controller_max_m_s):
        if type(speed_pct) is not int or not 1 <= speed_pct <= self.max_speed_pct:
            raise MotionSafetyError(f"速度百分比必须为 1–{self.max_speed_pct} 的整数")
        if not np.isfinite(controller_max_m_s) or controller_max_m_s <= 0:
            raise MotionSafetyError("控制器末端线速度上限无效")
        if controller_max_m_s * speed_pct / 100 > self.max_linear_speed_m_s:
            raise MotionSafetyError("按控制器读回的线速度上限换算后，指令超出现场限速")

    def require_segment(self, start_m, target_m):
        start = self.require_in_workspace(start_m, "实测 TCP")
        target = self.require_in_workspace(target_m, "目标 TCP")
        distance = float(np.linalg.norm(target - start))
        if distance > self.max_step_m:
            raise MotionSafetyError("单次 TCP 位移超出现场限幅")
        return distance


@dataclass(frozen=True)
class GripperOpeningLimits:
    """只张开验收需要的指令和读回范围，单位与 SDK 相同。"""

    open_speed_raw: int
    open_feedback_raw: tuple[int, int]
    completion_timeout_s: float

    def __post_init__(self):
        if type(self.open_speed_raw) is not int or not 1 <= self.open_speed_raw <= 1000:
            raise ValueError("open_speed_raw 必须为 SDK 支持的 1–1000 整数")
        value = self.open_feedback_raw
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 2
            or any(type(v) is not int for v in value)
            or not 0 <= value[0] <= value[1]
        ):
            raise ValueError("open_feedback_raw 需要两个现场实测的有序整数")
        object.__setattr__(self, "open_feedback_raw", tuple(value))
        timeout = self.completion_timeout_s
        if type(timeout) not in (int, float) or not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("夹爪动作时限必须为有限正数（s）")


@dataclass(frozen=True)
class GripperLimits:
    """限定本机试验过的指令及读回范围。夹爪开口反馈与指令采用不同字段。"""

    open_speed_raw: int
    close_speed_raw: int
    close_force_raw: int
    open_feedback_raw: tuple[int, int]
    held_feedback_raw: tuple[int, int]
    empty_closed_feedback_raw: int
    held_force_g: tuple[int, int]
    completion_timeout_s: float

    def __post_init__(self):
        opening = GripperOpeningLimits(self.open_speed_raw, self.open_feedback_raw, self.completion_timeout_s)
        object.__setattr__(self, "open_feedback_raw", opening.open_feedback_raw)
        for name, low, high in (("close_speed_raw", 1, 1000), ("close_force_raw", 50, 1000)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} 必须为 SDK 支持的 {low}–{high} 整数")
        for name, minimum in (("held_feedback_raw", 0), ("held_force_g", 1)):
            value = getattr(self, name)
            if (
                not isinstance(value, (list, tuple))
                or len(value) != 2
                or any(type(v) is not int for v in value)
                or not minimum <= value[0] <= value[1]
            ):
                raise ValueError(f"{name} 需要两个现场实测的有序整数")
            object.__setattr__(self, name, tuple(value))
        empty = self.empty_closed_feedback_raw
        # 空夹实测可越过名义零位。保留有符号读回，只核对三种状态的开口顺序。
        if (
            type(empty) is not int
            or empty >= self.held_feedback_raw[0]
            or self.held_feedback_raw[1] >= self.open_feedback_raw[0]
        ):
            raise ValueError("空夹闭合、实物夹持、张满反馈必须能相互区分")


class WorkcellCollision(TabletopModel):
    """从实测装配构造无虚拟工件的工位碰撞预测，和仿真执行各自持有模型数据。"""

    def __init__(self, config):
        super().__init__(config)
        self.data = initialize(self.model)
        # 现场方块由视觉独立验收，模型中的虚拟方块移出工位。
        self.data.qpos[self.object_qadr : self.object_qadr + 2] = (10.0, 10.0)
        self._finger_qadr = [int(self.model.joint(name).qposadr[0]) for name in SIGNS]
        self._finger_signs = np.array(list(SIGNS.values()))

    def set_jaw_width(self, width_m):
        # 实测张满可超出仿真执行器行程，静态预测按同一连杆几何放置碰撞体。
        angle = (
            width_to_angle(width_m)
            if width_m <= MAX_WIDTH
            else np.arctan2(LINK_X, LINK_Z) + np.arcsin((width_m / 2 - LINK_X) / np.hypot(LINK_X, LINK_Z))
        )
        self.data.qpos[self._finger_qadr] = self._finger_signs * angle

    def segment_rejection(self, start_rad, target_rad, current_gap_m, requested_gap_m):
        """按原端点和中点采样关节段及夹距，返回首个碰撞保护原因。"""
        widths = (
            (current_gap_m,)
            if requested_gap_m == current_gap_m
            else (current_gap_m, (current_gap_m + requested_gap_m) / 2, requested_gap_m)
        )
        joints = (
            (start_rad,)
            if np.array_equal(start_rad, target_rad)
            else (start_rad, (start_rad + target_rad) / 2, target_rad)
        )
        for gap in widths:
            self.set_jaw_width(gap)
            for joint in joints:
                safe, reason = self.reference_is_safe(joint, held=False)
                if not safe:
                    return reason
        return None


class InsertionGuard:
    """只用静态运动学和碰撞体。将场景移到 Base，所有工件按实测位姿重建。"""

    def __init__(self, site, snapshot, width, *, frame=None, estimate=None):
        from ..insertion import InsertionContacts

        self.site, self.snapshot, self.width = site, snapshot, width
        self.frame, self.estimate = frame, estimate
        spec = mujoco.MjSpec.from_file(str(INSERTION_SCENE))
        spec.body('base_link').pos[:] = 0
        spec.body('support').pos[:] = [0, 0, site.table - 0.025]
        spec.geom('support_top').size[:2] = [2., 2.]
        spec.geom('floor').pos[2] = -2.
        for i in range(4):
            spec.delete(spec.geom(f'table_leg_{i}'))
        for name in ('left_box', 'right_box'):
            spec.geom(name).size[:] = site.geometry.side_half
        spec.geom('target_box').size[:] = np.asarray(site.geometry.peg) / 2
        camera = site.calibration.camera_to_flange()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, camera[:3, :3].flatten())
        spec.body('link_6').add_geom(name='camera_envelope', type=mujoco.mjtGeom.mjGEOM_BOX,
                                     size=site.camera_half, pos=camera[:3, 3], quat=quat, mass=0)
        self.model = spec.compile()
        self.kin = ToolKinematics(self.model, 'grasp_site')
        self.contacts = InsertionContacts(self.model)
        self.data = initialize(self.model)
        self.update(width)

    def update(self, width, *, preview_centers=None):
        self.width = width
        for name, sign in SIGNS.items():
            self.data.joint(name).qpos[:] = sign * width_to_angle(width)
        for index, name in enumerate(('left_free', 'right_free')):
            pose = self.data.joint(name).qpos
            if self.estimate is None:  # 测力工具必须在无障碍的自由空间工作
                pose[:3] = [5 + index, 5, 5]
            else:
                centers = self.estimate.centers if preview_centers is None else preview_centers
                p, r = self.frame.to_base(centers[index], self.estimate.rotations[index])
                pose[:3] = p
                mujoco.mju_mat2Quat(pose[3:], r.flatten())

    @property
    def command_clearance(self):
        return self.site.tolerance + 0.00025

    def check(self, q, *, contact=False, feedback=False):
        snap, g = self.snapshot, self.site.geometry
        if np.any(np.rad2deg(q) <= snap.joint_low) or np.any(np.rad2deg(q) >= snap.joint_high):
            raise MotionSafetyError('插入关节限位')
        tcp, tool = self.kin.fk(q)
        self.site.motion.require_in_workspace(tcp, '插入预测 TCP')
        # 观察位、路径采样点和实测回读都要避开奇异位形。
        jp, jr = self.kin.jacobian(q)
        if np.linalg.cond(np.vstack([jp, 0.2 * jr])) > 1000:
            raise MotionSafetyError('持物路径接近关节奇异位形')
        tip = tcp + tool @ g.tip_tcp
        rotation = tool @ np.diag([1., -1., -1.])
        lowest, _ = bottom_clearances(tip[2] - self.site.table, rotation, g.peg)
        lowest += min(0., rotation[2, 2] * g.peg[2])
        # 仅插入回读允许到达桌面，以便立即止停和验收。预检、插值和发令都保留原净空。
        limit = 0. if contact and feedback else self.command_clearance
        if lowest < limit - 1e-9:
            raise MotionSafetyError('持物最低点触发桌面保护')
        if contact:
            if rotation[2, 2] < np.cos(np.deg2rad(self.site.servo['max_tilt_deg'])):
                raise MotionSafetyError('插入倾角超限')
            local, _ = self.frame.to_task(tip, rotation)
            if local[2] > g.height + self.site.clearance + 0.003:
                raise MotionSafetyError('插入卸载超过入口上限')
            if np.any(abs(local[:2]) > [self.site.servo['max_push_m'] + g.peg[0] / 2, g.peg[1] / 4]):
                raise MotionSafetyError('插入端偏离通道')
        self.data.qpos[:6] = q
        pose = self.data.joint('target_free').qpos
        pose[:3] = tip + rotation[:, 2] * g.peg[2] / 2
        mujoco.mju_mat2Quat(pose[3:], rotation.flatten())
        mujoco.mj_fwdPosition(self.model, self.data)
        for pair, kind, distance in zip(self.data.contact.geom, self.contacts.types(self.data), self.data.contact.dist):
            if kind == 0 or (kind == 4 and not contact):
                names = [self.model.geom(i).name for i in pair]
                raise MotionSafetyError(f'工位碰撞预测 · {names} · 模型有符号间距 {1000 * distance:.3f} mm')
        return tcp, tool

    def solve(self, start_q, target, *, contact=False, online=False):
        point, rotation = target
        point = self.site.motion.require_in_workspace(point, '候选目标')
        # 从候选 TCP 沿实际工具轴回到腕心，避免直接把法兰工作半径当成 TCP 半径。
        wrist = point - np.asarray(rotation)[:, 2] * self.site.wrist_tcp
        if np.linalg.norm(wrist - [0., 0., self.site.shoulder_z]) > self.site.wrist_reach:
            raise MotionSafetyError('候选位姿超出机械臂腕心可达范围')
        result = self.kin.solve_ik(point, start_q, rotation, position_tolerance=2e-6, damping=0.002,
                                   seed_weight=1e-6, max_iterations=24)
        if not result.success:
            raise MotionSafetyError(f'持物路径逆解失败 · {result.reason}')
        step = np.max(abs(result.q - start_q))
        if step > np.deg2rad(5):
            raise MotionSafetyError('逆解关节不连续')
        if online:
            self.check((start_q + result.q) / 2, contact=contact)
        self.check(result.q, contact=contact)
        return result.q

    def preview(self, targets, *, contact=False, start=None):
        """按笛卡尔线段采样完整过渡路径。返回末端关节解供试插分支继续预检。"""
        from ..control import rotation_matrix

        q = np.deg2rad(self.snapshot.state.joint_deg) if start is None else start
        p, r = self.check(q, contact=contact)
        for goal, tool in targets:
            turn = rotation_vector(tool, r)
            count = int(np.ceil(max(np.linalg.norm(goal - p) / 0.002, np.linalg.norm(turn) / 0.015)))
            for fraction in np.linspace(0., 1., max(1, count) + 1)[1:]:
                target = p + fraction * (goal - p), rotation_matrix(fraction * turn) @ r
                q = self.solve(q, target, contact=contact)
            p, r = goal, tool
        return q
