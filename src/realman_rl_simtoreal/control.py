"""运动学、坐标变换、关节路径与 TCP 控制。"""

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from . import ROBOT_MODEL


def transform(position, rotation):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, position
    return result


def transform_wrench(wrench, rotation, source_origin=(0., 0., 0.)):
    """将源系力/力矩转换到目标系。source_origin 是源原点在目标系中的位置（m）。

    只换表达轴、保留同一力矩参考点时用零平移。移至另一参考点时加 r × F。
    """
    force = rotation @ wrench[:3]
    return np.r_[force, rotation @ wrench[3:] + np.cross(source_origin, force)]


def validate_transform(matrix, label):
    """返回独立的刚体变换副本，平移使用米。"""
    try:
        result = np.array(matrix, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 必须是数值 4×4 齐次矩阵") from exc
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError(f"{label} 必须是有限的 4×4 齐次矩阵")
    rotation = result[:3, :3]
    if (
        not np.allclose(result[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"{label} 必须为右手刚体变换，最后一行应为 [0, 0, 0, 1]")
    result.setflags(write=False)
    return result


def euler_matrix(rpy):
    """固定轴 XYZ 欧拉角（弧度），R = Rz @ Ry @ Rx。"""
    values = np.asarray(rpy, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Expected three finite Euler angles in radians")
    roll, pitch, yaw = values
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def modified_dh_transform(a_m, d_m, alpha_rad, theta_rad):
    """改进 DH 单节从子坐标系到父坐标系的变换。长度为米，角度为弧度。"""
    ca, sa = np.cos(alpha_rad), np.sin(alpha_rad)
    ct, st = np.cos(theta_rad), np.sin(theta_rad)
    # Tx(a) @ Rx(alpha) @ Rz(theta) @ Tz(d)。
    rotation = np.array([[ct, -st, 0.0], [ca * st, ca * ct, -sa], [sa * st, sa * ct, ca]])
    position = np.array([a_m, 0.0, 0.0]) + rotation[:, 2] * d_m
    return transform(position, rotation)


SIGNS = {'4C2_Joint1': 1, '4C2_Joint2': 1, '4C2_Joint3': -1, '4C2_Joint4': -1, '4C2_Joint5': 1, '4C2_Joint6': 1}
CONTACT_MEASUREMENT = 'inward_pad_normal_projection_v1'
LINK_X, LINK_Z, MAX_ANGLE = 0.0223, 0.035591, 0.82


def angle_to_width(angle):
    """将主关节角度（rad）转换为模型夹指开口（m）。"""
    angle = float(angle)
    if not np.isfinite(angle) or not 0 <= angle <= MAX_ANGLE:
        raise ValueError('Gripper angle outside [0, .82] rad')
    return float(2 * (LINK_X * (1 - np.cos(angle)) + LINK_Z * np.sin(angle)))


MAX_WIDTH = angle_to_width(MAX_ANGLE)


def width_to_angle(width):
    """求合法开口（m）对应的主关节角度（rad），超出模型开口范围时抛出 ValueError。"""
    width = float(width)
    if not np.isfinite(width) or not 0 <= width <= MAX_WIDTH:
        raise ValueError(f'Width must be in [0, {MAX_WIDTH:.12g}] m; upstream model does not reach 70 mm')
    if width in (0, MAX_WIDTH):
        return 0.0 if width == 0 else MAX_ANGLE
    phi = np.arctan2(LINK_X, LINK_Z)
    return float(phi + np.arcsin((width / 2 - LINK_X) / np.hypot(LINK_X, LINK_Z)))


@dataclass(frozen=True)
class ArmState:
    joint_deg: np.ndarray
    controller_pose_m_rad: np.ndarray
    T_base_flange: np.ndarray
    error_codes: tuple[int, ...]
    request_start_s: float
    request_end_s: float

    @property
    def timestamp_s(self):
        """控制器查询收发中点，使用主机单调时钟，单位秒。"""
        return (self.request_start_s + self.request_end_s) / 2


@dataclass(frozen=True)
class GripperState:
    online: bool
    enabled: bool
    opening_raw: int
    force_g: int
    temperature_c: int
    mode: int
    error: int
    timestamp_s: float


@dataclass(frozen=True)
class CartesianFeedback:
    """同一控制时刻的实测 TCP、开口、控制器参考与可选的夹持确认。"""

    timestamp_s: float
    tcp_base_m: np.ndarray
    tcp_velocity_base_m_s: np.ndarray
    gripper_width_m: float
    gripper_width_velocity_m_s: float
    jaw_reference_m: float
    tcp_reference_base_m: np.ndarray
    ik_fraction: float
    grip_contact: bool | None = None

    def __post_init__(self):
        for name in ('tcp_base_m', 'tcp_velocity_base_m_s', 'tcp_reference_base_m'):
            vector = np.asarray(getattr(self, name), dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f'{name} requires a measured or controller-reported finite Base vector')
            object.__setattr__(self, name, vector)
        for name in (
            'timestamp_s',
            'gripper_width_m',
            'gripper_width_velocity_m_s',
            'jaw_reference_m',
            'ik_fraction',
        ):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != () or not np.isfinite(value):
                raise ValueError(f'{name} requires a finite value in the agreed SI units')
            object.__setattr__(self, name, value.item())
        # 物理仿真可能读到受压的微小有符号间距，参考值仍必须是非负米值。
        if self.jaw_reference_m < 0 or not 0 <= self.ik_fraction <= 1:
            raise ValueError('Jaw reference must be non-negative and the IK fraction must be in [0, 1]')
        if self.grip_contact is not None and type(self.grip_contact) is not bool:
            raise ValueError('Gripper contact feedback must be boolean or unavailable')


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
        if (
            model.nq < 6
            or model.nv < 6
            or not np.all(model.jnt_type[self.joint_ids] == mujoco.mjtJoint.mjJNT_HINGE)
            or not np.all(model.jnt_limited[self.joint_ids])
        ):
            raise ValueError("Kinematics requires six named, limited arm hinges")
        self.qadr = model.jnt_qposadr[self.joint_ids].copy()
        self.vadr = model.jnt_dofadr[self.joint_ids].copy()
        self.limits = model.jnt_range[self.joint_ids].copy()
        try:
            self.site_id = model.site("ee_site").id
        except KeyError as exc:
            raise ValueError("Missing ee_site in robot scene") from exc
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
        return (self._data.site_xpos[self.site_id].copy(), self._data.site_xmat[self.site_id].reshape(3, 3).copy())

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

    def solve_ik(
        self,
        target_position,
        initial_q,
        target_rotation=None,
        *,
        max_iterations=150,
        position_tolerance=1e-5,
        orientation_tolerance=1e-4,
        rotation_weight=0.2,
        damping=0.01,
        max_step=0.05,
        seed_weight=1e-4,
    ):
        """求解给定世界系位置（m）和 site 到世界系姿态的局部逆解。

        initial_q、角度容差与步长使用 rad，target_rotation 缺省时维持 home 姿态。
        返回 IKResult，越界、奇异或局部停滞时不会给出可执行关节目标。
        """
        iteration, pos_error, rot_error = 0, None, None
        try:
            q = self._angles(initial_q)
            seed = q.copy()
            target = np.asarray(target_position, dtype=float)
            rotation = (
                self.home_rotation.copy() if target_rotation is None else np.asarray(target_rotation, dtype=float)
            )
            if target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError("Target position must be three finite metres")
            if (
                rotation.shape != (3, 3)
                or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)
            ):
                raise ValueError("Target rotation must be a proper orthonormal 3x3 matrix")
            if not isinstance(max_iterations, (int, np.integer)) or not 0 <= max_iterations <= 1000:
                raise ValueError("max_iterations must be an integer in [0, 1000]")
            params = np.array(
                [position_tolerance, orientation_tolerance, rotation_weight, damping, max_step, seed_weight]
            )
            if not np.isfinite(params).all() or np.any(params[:5] <= 0) or seed_weight < 0 or damping < 1e-6:
                raise ValueError("Invalid IK tolerances, weights, damping or step bound")
            if np.max(np.abs(target)) > self.reach_bound or np.linalg.norm(target) > self.reach_bound:
                return IKResult(False, None, 0, None, None, "Target exceeds conservative reach bound")

            def evaluate(angles):
                position, actual_rotation = self._forward(angles)
                ep = target - position
                er = rotation_vector(rotation, actual_rotation)
                e = np.concatenate([ep, rotation_weight * er])
                cost = e @ e + seed_weight**2 * np.sum((angles - seed) ** 2)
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
                    return IKResult(
                        False,
                        None,
                        iteration,
                        pos_error,
                        rot_error,
                        "Stalled: singular, joint-limited or locally unreachable target",
                    )
            return IKResult(False, None, iteration, pos_error, rot_error, "Maximum iterations reached")
        except (
            ValueError,
            TypeError,
            OverflowError,
            FloatingPointError,
            np.linalg.LinAlgError,
            mujoco.FatalError,
        ) as exc:
            return IKResult(False, None, iteration, pos_error, rot_error, str(exc))


def rotation_matrix(vector):
    """将世界系轴角向量（rad）转换为 3×3 旋转矩阵。"""
    vector = np.asarray(vector, dtype=float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-15:
        return np.eye(3)
    quaternion = np.empty(4)
    matrix = np.empty(9)
    mujoco.mju_axisAngle2Quat(quaternion, vector / angle, angle)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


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


@dataclass(frozen=True)
class CartesianActionRequest:
    """Lift 的 Base 系位移和夹爪开口目标。"""

    tcp_delta_m: np.ndarray
    jaw_width_m: float


def limit_tcp_request(delta_m, *, speed_limit_m_s, control_period_s):
    """限制合成位移，防止三轴同时满幅时请求超过单周期上限。"""
    if speed_limit_m_s is None:
        return delta_m
    limit = speed_limit_m_s * control_period_s
    distance = np.linalg.norm(delta_m)
    return delta_m * (limit / distance) if distance > limit else delta_m


def project_tcp_reference(reference_m, actual_m, delta_m, *, smoothing, max_lag_m, workspace_low_m, workspace_high_m):
    """返回请求与 IK 前候选。调用端需先在同一坐标系内应用速度限幅。"""
    requested = reference_m + delta_m
    candidate = (1 - smoothing) * reference_m + smoothing * requested
    lag = candidate - actual_m
    norm = np.linalg.norm(lag)
    if norm > max_lag_m:
        candidate = actual_m + lag * (max_lag_m / norm)
    bounded = np.clip(candidate, workspace_low_m, workspace_high_m)
    return requested, bounded, not np.array_equal(candidate, bounded)


@dataclass(frozen=True)
class ObservationPose:
    """预设名称、世界系 TCP 位置（m）、工具旋转矩阵与六轴角度（度）。"""

    name: str
    tcp_m: tuple
    tool_rotation: tuple
    joints_deg: tuple

    def to_dict(self):
        values = asdict(self)
        return {
            key: (
                [list(row) if isinstance(row, tuple) else row for row in value] if isinstance(value, tuple) else value
            )
            for key, value in values.items()
        }


# 20261127 固定俯视录像的 Base/Grip_plus 位姿。世界系相对 Base 高 0.79 m。
# 关节角由已核对的 FK 反解，J6 采用等效的 -95.506°，避免仿真启动时多转一圈。
OBSERVATION_POSE = ObservationPose(
    'table_down',
    (0.3165687011, -0.0091145948, 0.8359635610),
    (
        (0.0473561487, -0.9988748890, 0.0025201766),
        (-0.9987720545, -0.0473142144, 0.0146883714),
        (-0.0145526052, -0.0032126667, -0.9998889441),
    ),
    (-2.688, 1.259, 95.733, 0.854, 82.904, -95.506),
)


def startup_contract():
    return dict(
        version=4,
        robot_model=ROBOT_MODEL,
        initial_joints_deg=[0.0] * 6,
        observation_pose=OBSERVATION_POSE.to_dict(),
        object_independent=True,
        handoff='policy_at_observation_pose',
        scene_profile='realman_transfer',
    )


def joint_edge_samples(start, end, spacing):
    samples = max(2, int(np.ceil(np.max(abs(end - start)) / spacing)) + 1)
    return np.linspace(start, end, samples)


def find_observation_route(start, goal, low, high, edge_is_safe):
    """优先走直达和经零位路径，再进行有界的双向 RRT-Connect 搜索。"""
    if edge_is_safe(start, goal):
        return 'direct', [goal]
    zero = np.zeros_like(start)
    if np.all((low <= zero) & (zero <= high)) and edge_is_safe(start, zero) and edge_is_safe(zero, goal):
        return 'via_zero', [zero, goal]
    if not edge_is_safe(start, start) or not edge_is_safe(goal, goal):
        return None, []

    # 固定种子便于用同一批回读复现离线路径选择。
    rng = np.random.default_rng(0)
    step = np.deg2rad(12.0)
    trees = (([start], [-1]), ([goal], [-1]))

    def extend(tree, toward):
        nodes, parents = tree
        index = int(np.argmin(np.max(abs(np.asarray(nodes) - toward), axis=1)))
        nearest = nodes[index]
        distance = np.max(abs(toward - nearest))
        if distance <= 1e-12:
            return index, True
        point = toward if distance <= step else nearest + (toward - nearest) * (step / distance)
        if not edge_is_safe(nearest, point):
            return None, False
        nodes.append(point)
        parents.append(index)
        return len(nodes) - 1, distance <= step

    def to_root(tree, index):
        nodes, parents = tree
        points = []
        while index >= 0:
            points.append(nodes[index])
            index = parents[index]
        return points

    for attempt in range(360):
        side = attempt % 2
        active, other = trees[side], trees[1 - side]
        sample = other[0][0] if attempt % 5 == 0 else rng.uniform(low, high)
        index, _ = extend(active, sample)
        if index is None:
            continue
        point = active[0][index]
        paired, joined = extend(other, point)
        while paired is not None and not joined:
            paired, joined = extend(other, point)
        if not joined:
            continue
        backward = to_root(active, index)
        forward = to_root(other, paired)
        path = backward[::-1] + forward[1:] if side == 0 else forward[::-1] + backward[1:]
        route = []
        index = 0
        while index < len(path) - 1:
            for next_index in range(len(path) - 1, index, -1):
                if edge_is_safe(path[index], path[next_index]):
                    route.append(path[next_index])
                    index = next_index
                    break
            else:
                return None, []
        return 'rrt_connect', route
    return None, []


def observation_solution(runtime, *, require_zero_path=True):
    """校验预设关节角对应的 FK 和腕姿，可同时核对仿真零位路径。"""
    profile = OBSERVATION_POSE
    q = np.deg2rad(profile.joints_deg)
    rotation = np.array(profile.tool_rotation)
    actual, actual_rotation = runtime.kinematics.fk(q)
    if not np.linalg.norm(actual - profile.tcp_m) < 1e-4:
        raise ValueError('Observation preset does not match robot geometry')
    if not np.linalg.norm(runtime.rotation_error(rotation, actual_rotation)) < 1e-3:
        raise ValueError('Observation preset orientation does not match robot geometry')
    if require_zero_path and not runtime.path_is_safe(np.zeros(6), q):
        raise ValueError('Fixed observation path is obstructed; startup aborted')
    return q, rotation


class CartesianController:
    """基于已完成观察位启动的 runtime 和初始工具姿态创建控制器。

    reference 和 orientation 是上一轮接受的 TCP 命令。execute 根据实际位姿限制
    参考滞后，选择本周期可执行的增量，再调用仿真执行器。
    """

    def __init__(self, runtime, orientation):
        if not runtime._prepared:
            raise RuntimeError('Traditional setup must finish before Cartesian control')
        self.robot = runtime
        self.orientation = np.array(orientation, dtype=float)
        self.reference = runtime.tcp_pose()[0]
        self.last_fraction = 1.0
        self.last_reason = None
        self.last_checks = {}

    def execute(self, delta_position, width, observer=None, *, delta_rotation=None):
        """执行一周期的平移（m）、旋转向量（rad）和夹爪开口目标（m）。

        迁移场景的平移输入在 Base 系，其他场景沿用世界系增量。
        observer 可接收物理步记录。返回请求、实际发出的参考、IK 接受比例和物理步数。
        遇到不合法输入时抛出 ValueError，无法通过预检时保留机械臂的上一参考。
        """
        robot = self.robot
        c = robot.config
        self.last_checks = dict(attempts=0, ik_failures=0, joint_limits=0, collision_rejections=0)
        delta = np.asarray(delta_position, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError('A finite Cartesian delta is required')
        speed_limit = c.tcp_request_speed_limit_m_s
        if speed_limit is not None:
            delta = limit_tcp_request(delta, speed_limit_m_s=speed_limit, control_period_s=c.control_period)
            delta = robot.data.body('base_link').xmat.reshape(3, 3) @ delta
        turn = np.zeros(3) if delta_rotation is None else np.asarray(delta_rotation, dtype=float)
        if turn.shape != (3,) or not np.isfinite(turn).all():
            raise ValueError('A finite Cartesian rotation delta is required')
        actual, actual_rotation = robot.tcp_pose()
        requested, candidate, workspace_limited = project_tcp_reference(
            self.reference,
            actual,
            delta,
            smoothing=c.cartesian_smoothing,
            max_lag_m=c.max_reference_lag,
            workspace_low_m=np.asarray(c.workspace_low),
            workspace_high_m=np.asarray(c.workspace_high),
        )
        requested_rotation = rotation_matrix(turn) @ self.orientation
        candidate_rotation = rotation_matrix(c.cartesian_smoothing * turn) @ self.orientation
        angular_lag = rotation_vector(candidate_rotation, actual_rotation)
        angle = np.linalg.norm(angular_lag)
        if delta_rotation is not None and angle > c.max_rotation_lag:
            candidate_rotation = rotation_matrix(angular_lag * c.max_rotation_lag / angle) @ actual_rotation
        self.last_fraction = 0.0
        self.last_reason = 'no_bounded_solution'
        start = robot.get_joint_state()['reference_rad']
        target = start.copy()
        accepted = self.reference.copy()
        accepted_rotation = self.orientation.copy()
        if (
            workspace_limited
            and np.linalg.norm(candidate - self.reference) < 1e-12
            and np.linalg.norm(rotation_vector(candidate_rotation, self.orientation)) < 1e-12
        ):
            self.last_reason = 'workspace_limit'
        else:
            # 沿同一笛卡尔增量逐次减半，寻找能同时满足 IK、关节限速与碰撞预检的一步。
            for index in range(12):
                fraction = 0.5**index
                point = self.reference + fraction * (candidate - self.reference)
                orientation = (
                    rotation_matrix(fraction * rotation_vector(candidate_rotation, self.orientation))
                    @ self.orientation
                )
                result = robot.kinematics.solve_ik(
                    point,
                    start,
                    orientation,
                    max_iterations=80,
                    damping=0.002,
                    max_step=0.02,
                    seed_weight=1e-6,
                    position_tolerance=2e-6,
                )
                self.last_checks['attempts'] += 1
                if not result.success:
                    self.last_checks['ik_failures'] += 1
                    self.last_reason = result.reason
                    continue
                if np.max(abs(result.q - start)) > c.joint_step + 1e-9:
                    self.last_reason = 'joint_reference_rate'
                    continue
                safe, reason = robot.reference_is_safe(result.q)
                if not safe:
                    category = 'joint_limits' if reason == 'joint_limit' else 'collision_rejections'
                    self.last_checks[category] += 1
                    self.last_reason = reason
                    continue
                target = result.q
                accepted = point
                accepted_rotation = orientation
                self.last_fraction = fraction
                self.last_reason = None
                break
        before = float(robot.data.time)
        robot.advance(target, width, observer=observer)
        self.reference = accepted
        self.orientation = accepted_rotation
        return dict(
            ik_fraction=self.last_fraction,
            ik_reason=self.last_reason,
            physics_steps=round((float(robot.data.time) - before) / c.physics_timestep),
            requested_tcp_m=requested.tolist(),
            commanded_tcp_m=accepted.tolist(),
            workspace_limited=workspace_limited,
            requested_rotation=requested_rotation.tolist(),
            commanded_rotation=accepted_rotation.tolist(),
        )
