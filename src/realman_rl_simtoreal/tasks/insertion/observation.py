"""从腕部测量和交互响应维护通道估计，不持有模拟器。"""
import numpy as np

from ...robot.control.kinematics import rotation_matrix
from ...robot.perception.insertion import locate_sides
from .config import BLOCK, TABLE
from .geometry import slot


class SlotEstimate:
    def __init__(self, frame, base, measure=None):
        self.centers = np.empty((2, 3))
        self.rotations = np.empty((2, 3, 3))
        self.visible = np.zeros(2, bool)
        self.last_seen = np.zeros(2)
        self.confidence = np.zeros(2)
        self.captures = 0
        self.observe(frame, base, measure)
        if not self.visible.all():
            raise ValueError('Both side blocks must be visible at the observation pose')
        self.initial = self.centers.copy()
        self.initial_gap = slot(self.centers, self.rotations)[2]

    def observe(self, frame, base, measure=None):
        origin, axes = base
        self.captures += 1
        self.visible[:] = False
        detections = locate_sides(frame, BLOCK[0], TABLE+BLOCK[2]-origin[2])
        centers = np.zeros((2, 3))
        rotations = np.stack([np.eye(3)]*2)
        for i, found in enumerate(detections):
            if found is None:
                continue
            pos, yaw, score = found
            centers[i] = origin + axes @ pos
            rotations[i] = axes @ rotation_matrix(np.array([0., 0., yaw]))
            self.last_seen[i] = frame.timestamp
            self.visible[i] = True
            self.confidence[i] = score
        if measure is not None:
            measure(centers, rotations)
        self.centers[self.visible] = centers[self.visible]
        self.rotations[self.visible] = rotations[self.visible]

    def propagate(self, before, current, guide):
        """受侧向载荷且贴近入口时，用实际运动与接触边的交集估计推拨行程。"""
        self.visible[:] = False
        if not guide.push or guide.retract or current.tip[2] > .0415:
            return
        sign = guide.direction
        i = int(sign > 0)
        dx = sign * ((current.tip-before.tip) @ before.axis)
        if dx <= 0 or abs(current.wrench[0]) < .045:
            return
        # 倾斜底边到达侧壁后才累计，避免将接触前的空行程计为推拨。
        travel = sign*((current.tip-before.center) @ before.axis) + .010 - before.gap/2
        motion = np.clip(travel, 0., dx)
        self.centers[i] += sign * before.axis * motion
        self.confidence[i] *= np.exp(-motion/.006)
