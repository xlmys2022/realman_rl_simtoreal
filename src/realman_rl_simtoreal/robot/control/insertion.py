"""入口对准和接触退让。增量在插入块底面中心定义，再转换为 TCP 增量。"""
import numpy as np
from .kinematics import rotation_matrix, rotation_vector


class ContactGuide:
    """仅使用本体、腕力与估计的物块几何。每个控制周期更新一次。"""

    def __init__(self, projected, margins, yaw_relief):
        # 优先拨向剩余空间大的侧块，兼顾旋转时短边越界的风险。
        score = projected.min(axis=1)+.15*projected[:, 0]+.5*margins
        self.direction = 1 if score[1] >= score[0] else -1
        # 两块都贴近边界时，优先让偏航较大的块旋向通道方向以减小横向包络。
        # 若长边方向不足以容纳预计行程，则沿用原剩余空间评分。
        side = int(np.argmax(yaw_relief))
        if (margins.max() < .0011 and margins[side] > 0 and projected[side, 0] > 0
                and margins[side]+yaw_relief[side] > margins.max()):
            self.direction = 2*side-1
        self.last_margin = margins
        self.last_gap = None
        self.push = False
        self.opened = False
        self.trim = 0.
        self.moment = 0.
        self.best_gap = 0.
        self.stalled = 0
        self.retry = False
        self.retract = False
        self.blocked_steps = 0
        self.edge_loads = 0
        self.last_height = None

    def update(self, s, margins):
        h = s.tip[2]
        # 推拨位移只是估计。回正后以低速试插的轴向载荷与实际下降量复核。
        blocked = (self.opened and .038 < h < .0415 and s.wrench[2] > .28
                   and self.last_height is not None and self.last_height-h < .0001)
        self.last_height = h
        self.blocked_steps = self.blocked_steps+1 if blocked else max(0, self.blocked_steps-1)
        i = int(self.direction > 0)
        closing = self.last_margin[i]-margins[i]
        self.last_margin = margins
        risk = self.push and margins[i] < .0011 and closing > .00008
        # 较大的横向阻力却没有相应的开口增长，继续硬推易引起指间滑移。
        if self.last_gap is None:
            self.initial_gap = self.last_gap = s.gap
        stuck = (s.gap-self.initial_gap > .0005 and abs(s.wrench[0]) > .38
                 and s.gap-self.last_gap < .00012)
        self.last_gap = s.gap
        # 长距离推拨后航向和滑移误差会累积，达到试插宽度即先回正试探。
        long_push = self.push and s.gap-self.initial_gap > .008 and s.gap >= .0206
        self.opened |= long_push or s.gap >= .0215 or h < .037 or (
            (risk or self.stalled >= 8) and s.gap >= .02045)
        # 未知夹持高度可能让低边已触顶而名义高度始终略高于进入阈值。
        # 同一入口高度带内反复承载后转入限速横拨，抬离时清空计数。
        if not (self.push or self.opened or self.retract) and .04045 <= h < .0412:
            self.edge_loads += int(s.wrench[2] > .28)
        else:
            self.edge_loads = 0
        self.push = not self.opened and (h < .04045 or self.edge_loads >= 3
                                         or self.push and h < .0412)
        if s.gap > self.best_gap+.0002:
            self.best_gap = s.gap
            self.stalled = 0
        self.stalled = self.stalled+1 if self.push else 0
        # 按每步最多拨动 0.45 mm 外推。临近开口目标时避免换到余量更小的一侧。
        predicted_loss = closing*max(0., .0215-s.gap)/.00045
        switch = risk and (predicted_loss > margins[i] or margins[1-i] > margins[i])
        if self.push and (self.stalled >= 14 or switch or stuck) and not self.retry:
            # 接近边界或拨动 0.7 s 仍无开口增量，先卸载、抬离，再从另一侧重新引导。
            self.retry = self.retract = True
        if self.retract:
            if h < .0422:
                return np.array([0., 0., .001, 0., 0., 0.])
            self.direction *= -1
            self.retract = False
        # 腕部到名义底面约 300 mm。减去横向力的力矩后，正值表示左边触顶。
        moment = s.wrench[4]-.300*s.wrench[0]
        self.moment = .5*self.moment+.5*moment
        if self.opened and .038 < h < .041 and s.wrench[2] > .35:
            self.trim = np.clip(self.trim+np.clip(.035*self.moment, -.00032, .00032),
                                -.0018, .0018)
        if self.blocked_steps >= 6:
            # 估计已打开但仍顶住时，先卸载，再按当前力矩修正后的中心试插。
            self.blocked_steps = 0
            return np.array([0., 0., .0008, 0., 0., 0.])
        return guidance(s.tip, s.rotation, s.center, s.axis, s.gap, s.wrench[2],
                        s.reference-s.tcp, self)


def guidance(tip, rotation, center, axis, gap, load, lag, contact=None):
    """开口不足时用一条底边引导入槽，避免水平压住两个顶面。"""
    h = tip[2]
    desired = np.array([axis, [-axis[1], axis[0], 0.], [0., 0., 1.]]).T
    error = center[:2]-tip[:2]
    narrow = gap < .0206 and h > .037
    entered = h < .04025
    sign = 1
    if contact:
        sign = contact.direction
        narrow, entered = not contact.opened, contact.push
        error += contact.trim*axis[:2]
    if narrow:
        # 绕通道切向倾斜。先让低边避开顶面，进入后再向外拨动。
        desired = desired @ rotation_matrix(np.array([0., sign*(.095 if contact else .065), 0.]))
        shift = (.020-gap)*.5 + (.003 if entered else .00065)
        if contact and not entered:
            shift += .001
        error += sign*(shift if entered else -shift)*axis[:2]
    turn = rotation_vector(desired, rotation)
    blocked = np.clip((load-.15)/.45, 0., 1.)
    # 参考滞后包含伺服尚未走完的距离。接近入口时提前刹车，受阻时卸载。
    goal = .03995 if entered and np.linalg.norm(turn) > .02 and h > .038 else .001
    if narrow:
        goal = .04
    if h > .04025 and not (contact and entered) and (np.linalg.norm(error) > .0004 or np.linalg.norm(turn) > .012):
        goal = .042
    dz = np.clip(.75*(goal-h)-lag[2], -.002, .00035)
    if narrow and entered:
        dz = np.clip(.5*((.04015 if contact else .04)-h)-.5*lag[2], -.0001, .00015)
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
