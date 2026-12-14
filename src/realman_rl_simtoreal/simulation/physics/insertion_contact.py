"""插入场景的接触白名单与三刚体的物理步记录。"""
import numpy as np
import mujoco

from .grasp_contact import PAD_PENETRATION, SUPPORT_PENETRATION, UNEXPECTED_PENETRATION
from .model import require


class InsertionContacts:
    """允许物块互推、桌面支撑和指垫夹持。夹指直接推侧块属于非法接触。"""

    def __init__(self, model):
        self.target, left, right, table = [
            model.geom(s).id for s in ('target_box', 'left_box', 'right_box', 'support_top')]
        self.kinds = np.zeros((model.ngeom, model.ngeom), dtype=np.uint8)
        for i in range(model.ngeom):
            if model.geom(i).name.startswith(('left_rail_', 'right_rail_')):
                self.kinds[i, table] = self.kinds[table, i] = 3
            for k, name in enumerate(('left_pad_', 'right_pad_'), 1):
                if model.geom(i).name.startswith(name):
                    self.kinds[i, self.target] = self.kinds[self.target, i] = k
        for i in (self.target, left, right):
            self.kinds[i, table] = self.kinds[table, i] = 3
        for i, j in ((self.target, left), (self.target, right), (left, right)):
            self.kinds[i, j] = self.kinds[j, i] = 4
        self.limits = np.array([UNEXPECTED_PENETRATION, PAD_PENETRATION, PAD_PENETRATION,
                                SUPPORT_PENETRATION, .0003])

    def types(self, data):
        pairs = data.contact.geom
        return self.kinds[pairs[:, 0], pairs[:, 1]]

    def check(self, data):
        require(np.all(data.contact.dist >= -self.limits[self.types(data)]),
                'Unexpected collision or excessive penetration')

    def grip(self, model, data):
        # 双指真实接触压力只用于夹持验收，不进入策略。
        result = np.zeros(2)
        force = np.empty(6)
        for i, kind in enumerate(self.types(data)):
            if kind in (1, 2):
                mujoco.mj_contactForce(model, data, i, force)
                result[kind - 1] += force[0]
        return result
