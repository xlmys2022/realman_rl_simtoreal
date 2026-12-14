"""入口对准和接触退让。增量在插入块底面中心定义，再转换为 TCP 增量。"""
import numpy as np
from .kinematics import rotation_matrix, rotation_vector


def guidance(tip, rotation, center, axis, gap, load, lag):
    """开口不足时用一条底边引导入槽，避免水平压住两个顶面。"""
    h = tip[2]
    desired = np.array([axis, [-axis[1], axis[0], 0.], [0., 0., 1.]]).T
    error = center[:2]-tip[:2]
    narrow = gap < .0206 and h > .037
    entered = h < .04025
    if narrow:
        # 绕通道切向倾斜约 3.7°。先让低边避开右块顶面，进入后再向右拨动。
        desired = desired @ rotation_matrix(np.array([0., .065, 0.]))
        shift = (.020-gap)*.5 + (.003 if entered else .00065)
        error += (shift if entered else -shift)*axis[:2]
    turn = rotation_vector(desired, rotation)
    blocked = np.clip((load-.15)/.45, 0., 1.)
    # 参考滞后包含伺服尚未走完的距离。接近入口时提前刹车，受阻时卸载。
    goal = .03995 if entered and np.linalg.norm(turn) > .02 and h > .038 else .001
    if narrow:
        goal = .04
    if h > .04025 and (np.linalg.norm(error) > .0004 or np.linalg.norm(turn) > .012):
        goal = .042
    dz = np.clip(.75*(goal-h)-lag[2], -.002, .00035)
    if narrow and entered:
        dz = np.clip(.5*(.04-h)-.5*lag[2], -.0001, .00015)
    if not narrow and .038 < h < .044:
        # 槽口已打开，在回正和对准完成前限制下插速度。
        dz = max(dz, -.00045)
        if abs(error @ axis[:2]) > .00035 or np.linalg.norm(turn) > .014:
            dz = np.clip(.0403-h-lag[2], -.0002, .0004)
    dz = (1.-blocked)*dz + .0005*blocked
    lateral = np.clip(.55*error-.30*lag[:2], -.0015, .0015)
    if narrow and entered:
        lateral = np.clip(.38*error, -.00045, .00045)
    return np.r_[lateral, dz, np.clip(.42*turn, -.012, .012)]


def combine(base, residual, offset):
    """先合成动作再旋转力臂，避免调整姿态时插入端大幅横移。"""
    delta = base + residual
    rotation = rotation_matrix(delta[3:])
    return delta[:3]+offset-rotation@offset, delta[3:]
