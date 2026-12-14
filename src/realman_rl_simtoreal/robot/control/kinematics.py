"""基于 MuJoCo site 的法兰正运动学、雅可比和阻尼最小二乘逆运动学。"""

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class IKResult:
    """逆解成功时 q 为六轴角度（rad），失败时保留残差及原因供调用方检查。"""
    success: bool
    q: np.ndarray | None  # Six radians on success; never an executable candidate on failure.
    iterations: int
    position_error: float | None  # metres
    orientation_error: float | None  # radians, shortest rotation angle
    reason: str | None = None


def rotation_vector(target, current):
    """返回世界系中的最短旋转向量（rad），对应 target @ current.T。"""
    quat, vector = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(target @ current.T).reshape(9))
    if quat[0] < 0:  # Choose the shortest quaternion representative, including near pi.
        quat *= -1
    mujoco.mju_quat2Vel(vector, quat, 1.0)
    return vector


class Kinematics:
    """用模型的 ee_site 求法兰 FK、雅可比和局部 IK。

    model 须含六轴转动关节及固定在 link_6 的 ee_site。关节按 joint_1 到 joint_6
    排序，单位 rad。home_position 和 home_rotation 表示 home 的世界系位姿。
    计算复用实例私有的 MjData，供单线程调用。
    """

    def __init__(self, model):
        self.model = model
        self.joint_ids = np.array([model.joint(f"joint_{i}").id for i in range(1, 7)])
        if (model.nq < 6 or model.nv < 6
                or not np.all(model.jnt_type[self.joint_ids] == mujoco.mjtJoint.mjJNT_HINGE)
                or not np.all(model.jnt_limited[self.joint_ids])):
            raise ValueError("Kinematics requires six named, limited arm hinges")
        self.qadr = model.jnt_qposadr[self.joint_ids].copy()
        self.vadr = model.jnt_dofadr[self.joint_ids].copy()
        self.limits = model.jnt_range[self.joint_ids].copy()
        try:
            self.site_id = model.site("ee_site").id
        except KeyError as exc:
            raise ValueError("Missing ee_site; rerun build_dynamics_model.py") from exc
        if model.site_bodyid[self.site_id] != model.body("link_6").id:
            raise ValueError("ee_site must be attached to link_6")
        self._data = mujoco.MjData(model)
        self.home_q = model.key_qpos[model.key("home").id, self.qadr].copy()
        self.home_position, self.home_rotation = self.fk(self.home_q)
        # Triangle inequality along the fixed-base chain: conservative reach
        # sphere about the world origin, not an assertion of actual workspace.
        body = int(model.site_bodyid[self.site_id])
        self.reach_bound = float(np.linalg.norm(model.site_pos[self.site_id]))
        while body:
            self.reach_bound += float(np.linalg.norm(model.body_pos[body]))
            body = int(model.body_parentid[body])

    def _angles(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite joint angles in radians")
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            raise ValueError("Joint angle outside position limits")
        return q.copy()

    def _forward(self, q):
        # This is private calculation data, never the dynamics MjData.
        self._data.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, self._data)
        return (self._data.site_xpos[self.site_id].copy(),
                self._data.site_xmat[self.site_id].reshape(3, 3).copy())

    def fk(self, q):
        """输入六轴角度（rad），返回世界系位置（m）和 site 到世界系的 3×3 旋转矩阵。"""
        return self._forward(self._angles(q))

    def jacobian(self, q):
        """输入六轴角度（rad），返回将 qdot 映射到世界系线速度和角速度的两个 3×6 矩阵。"""
        self._forward(self._angles(q))
        jacp = np.empty((3, self.model.nv))
        jacr = np.empty_like(jacp)
        mujoco.mj_jacSite(self.model, self._data, jacp, jacr, self.site_id)
        return jacp[:, self.vadr].copy(), jacr[:, self.vadr].copy()

    def solve_ik(self, target_position, initial_q, target_rotation=None, *, max_iterations=150,
                 position_tolerance=1e-5, orientation_tolerance=1e-4,
                 rotation_weight=0.2, damping=0.01, max_step=0.05, seed_weight=1e-4):
        """求解给定世界系位置（m）和 site 到世界系姿态的局部逆解。

        initial_q、角度容差与步长使用 rad，target_rotation 缺省时维持 home 姿态。
        返回 IKResult，越界、奇异或局部停滞时不会给出可执行关节目标。
        """
        iteration, pos_error, rot_error = 0, None, None
        try:
            q = self._angles(initial_q)
            seed = q.copy()
            target = np.asarray(target_position, dtype=float)
            rotation = self.home_rotation.copy() if target_rotation is None else np.asarray(target_rotation, dtype=float)
            if target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError("Target position must be three finite metres")
            if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                    or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
                    or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)):
                raise ValueError("Target rotation must be a proper orthonormal 3x3 matrix")
            if not isinstance(max_iterations, (int, np.integer)) or not 0 <= max_iterations <= 1000:
                raise ValueError("max_iterations must be an integer in [0, 1000]")
            params = np.array([position_tolerance, orientation_tolerance, rotation_weight, damping, max_step, seed_weight])
            if not np.isfinite(params).all() or np.any(params[:5] <= 0) or seed_weight < 0 or damping < 1e-6:
                raise ValueError("Invalid IK tolerances, weights, damping or step bound")
            if np.max(np.abs(target)) > self.reach_bound or np.linalg.norm(target) > self.reach_bound:
                return IKResult(False, None, 0, None, None, "Target exceeds conservative reach bound")

            def evaluate(angles):
                position, actual_rotation = self._forward(angles)
                ep = target - position
                er = rotation_vector(rotation, actual_rotation)
                e = np.concatenate([ep, rotation_weight * er])
                cost = e @ e + seed_weight**2 * np.sum((angles - seed)**2)
                if not np.isfinite(e).all() or not np.isfinite(cost):
                    raise ValueError("Non-finite IK residual or cost")
                return e, float(np.linalg.norm(ep)), float(np.linalg.norm(er)), float(cost)

            for iteration in range(max_iterations + 1):
                error, pos_error, rot_error, cost = evaluate(q)
                if pos_error <= position_tolerance and rot_error <= orientation_tolerance:
                    return IKResult(True, q.copy(), iteration, pos_error, rot_error)
                if iteration == max_iterations:
                    break
                jp, jr = self.jacobian(q)
                jac = np.vstack([jp, rotation_weight * jr])
                # 以任务空间残差拟合关节增量。阻尼稳定近奇异逆解，
                # 种子正则项使同一目标优先使用靠近初始姿态的解。
                hessian = jac.T @ jac + (damping**2 + seed_weight**2) * np.eye(6)
                rhs = jac.T @ error + seed_weight**2 * (seed - q)
                step = np.linalg.solve(hessian, rhs)
                if not np.isfinite(step).all():
                    raise ValueError("Non-finite IK step")
                step *= min(1.0, max_step / max(float(np.max(np.abs(step))), 1e-30))
                accepted = False
                for scale in (1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
                    candidate = np.clip(q + scale * step, self.limits[:, 0], self.limits[:, 1])
                    if np.max(np.abs(candidate - q)) < 1e-12:
                        continue
                    if evaluate(candidate)[3] < cost - 1e-18:
                        q, accepted = candidate, True
                        break
                if not accepted:
                    return IKResult(False, None, iteration, pos_error, rot_error,
                                    "Stalled: singular, joint-limited or locally unreachable target")
            return IKResult(False, None, iteration, pos_error, rot_error, "Maximum iterations reached")
        except (ValueError, TypeError, OverflowError, FloatingPointError, np.linalg.LinAlgError, mujoco.FatalError) as exc:
            return IKResult(False, None, iteration, pos_error, rot_error, str(exc))


def rotation_matrix(vector):
    """将世界系轴角向量（rad）转换为 3×3 旋转矩阵。"""
    vector=np.asarray(vector,dtype=float)
    angle=float(np.linalg.norm(vector))
    if angle<1e-15:return np.eye(3)
    quaternion=np.empty(4);matrix=np.empty(9)
    mujoco.mju_axisAngle2Quat(quaternion,vector/angle,angle)
    mujoco.mju_quat2Mat(matrix,quaternion)
    return matrix.reshape(3,3)


class ToolKinematics(Kinematics):
    """按 tcp_site 选择工具端点，复用 Kinematics 的 fk、jacobian 和 solve_ik。

    tcp_site 必须与 link_6 刚性相连。home_position 和 home_rotation 随工具点更新，
    关节角仍使用 rad，所有工具位姿均以世界系表示。
    """

    def __init__(self, model, tcp_site):
        super().__init__(model)
        try:
            site = model.site(tcp_site).id
        except KeyError as exc:
            raise ValueError("Missing TCP site: " + tcp_site) from exc
        body = int(model.site_bodyid[site])
        while body and body != model.body("link_6").id:
            if model.body_jntnum[body]:
                raise ValueError("TCP must be rigidly attached to link_6")
            body = int(model.body_parentid[body])
        if not body:
            raise ValueError("TCP must belong to the arm")
        self.site_id = site
        self.home_position, self.home_rotation = self.fk(self.home_q)
        body = int(model.site_bodyid[site])
        self.reach_bound = float(np.linalg.norm(model.site_pos[site]))
        while body:
            self.reach_bound += float(np.linalg.norm(model.body_pos[body]))
            body = int(model.body_parentid[body])

    def body_pose(self, q, body_name):
        """输入关节角（rad）和刚体名，返回其世界系位置（m）和姿态矩阵。"""
        self._forward(self._angles(q))
        body = self.model.body(body_name).id
        return self._data.xpos[body].copy(), self._data.xmat[body].reshape(3, 3).copy()
