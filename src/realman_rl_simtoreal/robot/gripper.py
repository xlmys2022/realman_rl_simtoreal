"""EG2-4C2 连杆几何。模型关节用 rad，夹指内侧净距用 m。"""

import numpy as np


SIGNS = {'4C2_Joint1': 1, '4C2_Joint2': 1, '4C2_Joint3': -1,
         '4C2_Joint4': -1, '4C2_Joint5': 1, '4C2_Joint6': 1}
CONTACT_MEASUREMENT = 'inward_pad_normal_projection_v1'
LINK_X, LINK_Z, MAX_ANGLE = .0223, .035591, .82


def angle_to_width(angle):
    """将主关节角度（rad）转换为模型夹指开口（m）。"""
    angle = float(angle)
    if not np.isfinite(angle) or not 0 <= angle <= MAX_ANGLE:
        raise ValueError('Gripper angle outside [0, .82] rad')
    return float(2*(LINK_X*(1-np.cos(angle))+LINK_Z*np.sin(angle)))


MAX_WIDTH = angle_to_width(MAX_ANGLE)


def width_to_angle(width):
    """求合法开口（m）对应的主关节角度（rad），超出模型开口范围时抛出 ValueError。"""
    width = float(width)
    if not np.isfinite(width) or not 0 <= width <= MAX_WIDTH:
        raise ValueError(f'Width must be in [0, {MAX_WIDTH:.12g}] m; upstream model does not reach 70 mm')
    if width in (0, MAX_WIDTH):
        return 0.0 if width == 0 else MAX_ANGLE
    phi = np.arctan2(LINK_X, LINK_Z)
    return float(phi+np.arcsin((width/2-LINK_X)/np.hypot(LINK_X, LINK_Z)))
