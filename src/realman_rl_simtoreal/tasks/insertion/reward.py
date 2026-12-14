"""按有效插入进展给分，推拨和短时抬升没有额外的动作方向惩罚。"""
import numpy as np


def potential(s):
    h = s.tip[2]
    align = np.linalg.norm(s.tip[:2]-s.center[:2])
    tilt = np.linalg.norm(s.rotation[:2, 2])
    return (250*(.05-max(h, .001)) - 250*align - 3*tilt
            + 500*min(s.gap-.0205, 0.))


def reward(before, after, margin, residual, previous, reason):
    force = np.linalg.norm(after.wrench[:3])
    value = (potential(after)-potential(before) - .015
             - .08*max(force-.5, 0.) - .015*np.sum(residual**2)
             - .008*np.sum((residual-previous)**2) - .04*max(1-margin/.001, 0.))
    if reason == 'success':
        value += 12.
    elif reason:
        value -= 4. if reason == 'time_limit' else 10.
    return float(value)
