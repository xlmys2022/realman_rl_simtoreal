"""插入几何在桌面世界系下计算。物块位姿最后四维为 MuJoCo wxyz。"""
import numpy as np
from .config import AREA_HALF, BLOCK, CENTER, PEG, SPACING, TABLE

# 每级分别为左右物块独立扰动的半幅，单位 mm、mm、度。
LEVELS = ((0, 0, 0), (1, 1, 2), (2, 2, 5), (3, 2, 7), (4, 3, 9), (6, 3, 12))


def sample_sides(rng, level):
    dx, dy, degrees = LEVELS[level]
    poses = np.empty((2, 3))
    for i, sign in enumerate((-1, 1)):
        while True:
            x, y, yaw = rng.uniform(-1., 1., 3) * (dx*.001, dy*.001, np.deg2rad(degrees))
            x += sign * SPACING/2
            extent = BLOCK[0]/2 * (abs(np.cos(yaw))+abs(np.sin(yaw)))
            if abs(x)+extent <= AREA_HALF[0] and abs(y)+extent <= AREA_HALF[1]:
                poses[i] = CENTER[0]+x, CENTER[1]+y, yaw
                break
    return poses


def matrices(quat):
    """向量化地处理每个物理步，包含可能倾倒的侧块。"""
    w, x, y, z = np.moveaxis(quat, -1, 0)
    entries = (1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
               2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
               2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))
    return np.stack(entries, axis=-1).reshape(quat.shape[:-1]+(3, 3))


def boundary_margin(positions, rotations):
    # 盒子在各轴的投影半径等于三个半边的绝对投影之和，等价于检查全部八个顶点。
    radii = np.abs(rotations[..., :2, :]) @ (np.array(BLOCK)/2)
    return (AREA_HALF - np.abs(positions[..., :2]-CENTER)-radii).min(axis=(-2, -1))


def slot(centers, rotations):
    """沿两侧内表面法向的角平分线估计通道。仅依赖可替换的物块位姿。"""
    yaw = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    angle = yaw.mean()
    axis = np.array([np.cos(angle), np.sin(angle), 0.])
    half = np.abs(axis @ rotations) @ (np.array(BLOCK)/2)
    gap = (centers[1]-centers[0]) @ axis - half.sum()
    center = centers.mean(axis=0) + axis*((half[0]-half[1])*.5)
    return center, axis, gap, yaw


def physical_status(poses, velocities, gripped):
    """独立于 TCP 和奖励，按真实盒体位置验收。顶在侧块上、歪插或绕到外面都不能成功。"""
    positions = poses[..., :3]
    rotation = matrices(poses[..., 3:])
    margin = boundary_margin(positions[:, 1:], rotation[:, 1:])
    peg = rotation[:, 0]
    bottom = positions[:, 0]-peg[:, :, 2]*(PEG[2]/2)
    highest = bottom[:, 2]-TABLE + np.abs(peg[:, 2, :2]) @ (np.array(PEG[:2])/2)
    # 在插入块自身坐标中，两侧中心须在相反方向，且两侧均有充分的竖向和横向重叠。
    relative = (positions[:, 1:]-bottom[:, None, :]) @ peg
    between = (relative[:, 0, 0] < -.025) & (relative[:, 1, 0] > .025)
    overlap = (np.abs(relative[:, :, 1]) < .010).all(axis=1) & (
        np.abs(positions[:, 1:, 2]-TABLE-.020) < .003).all(axis=1)
    stable = (np.linalg.norm(velocities[..., :3], axis=-1).max(axis=1) < .003) & (
        np.linalg.norm(velocities[..., 3:], axis=-1).max(axis=1) < .12)
    good = (between & overlap & gripped & stable & (margin >= 0) &
            (peg[:, 2, 2] >= np.cos(np.deg2rad(5.))) & (highest <= .002) & (highest >= -.0003))
    return margin, good, .040-highest[-1]
