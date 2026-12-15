"""真实物理进展只在奖励通路使用，视觉更新本身没有奖励。"""
import numpy as np

from .config import PEG, TABLE
from .geometry import matrices, slot


def potential(poses):
    rotations = matrices(poses[:, 3:])
    tip = poses[0, :3] - rotations[0, :, 2]*(PEG[2]/2)
    center, _, gap, _ = slot(poses[1:, :3], rotations[1:])
    align = np.linalg.norm(tip[:2]-center[:2])
    tilt = np.linalg.norm(rotations[0, :2, 2])
    return (250*(.05-max(tip[2]-TABLE, .001)) - 250*align - 3*tilt
            + 500*min(gap-.0205, 0.))


def reward(progress, wrench, margin, action, previous, reason):
    force = np.linalg.norm(wrench[:3])
    value = (progress - .015 - .08*max(force-.5, 0.) - .015*np.sum(action**2)
             - .008*np.sum((action-previous)**2) - .04*max(1-margin/.001, 0.))
    if reason == 'success':
        value += 12.
    elif reason:
        value -= 4. if reason == 'time_limit' else 10.
    return float(value)
