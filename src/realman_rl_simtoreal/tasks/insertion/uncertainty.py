"""每回合的隐变量。仅供仿真复位、传感器模拟和离线核验使用。"""
from dataclasses import dataclass
import numpy as np
from ...robot.control.kinematics import rotation_matrix, rotation_vector


@dataclass(frozen=True)
class Conditions:
    # 分别按左、右排列。长度 m、角度 rad、质量 kg。
    masses: tuple = (.06656, .06656)
    floor_mu: tuple = (.38, .38)
    peg_mu: tuple = (.28, .28)
    grip_x_z_pitch: tuple = (0., 0., 0.)
    bias_xy_yaw: tuple = ((0., 0., 0.), (0., 0., 0.))
    rail_delta: tuple = (0., 0.)

    def measure(self, centers, rotations):
        """只对每次新视觉测量施加一次回合固定偏差，不在历史估计上重复叠加。"""
        for i, (x, y, yaw) in enumerate(self.bias_xy_yaw):
            centers[i, :2] += (x, y)
            rotations[i] = rotation_matrix(np.array([0., 0., yaw])) @ rotations[i]
            # 限制位姿分辨率，避免从微米级桌面压陷反推隐藏质量。
            centers[i] = np.round(centers[i], 4)
            vector = rotation_vector(rotations[i], np.eye(3))
            rotations[i] = rotation_matrix(np.deg2rad(np.round(np.rad2deg(vector), 1)))
        return centers, rotations


def sample_conditions(rng, difficulty):
    if difficulty not in range(5):
        raise ValueError('Invalid uncertainty')
    if not difficulty:
        return Conditions()
    masses = tuple(rng.uniform(.042, .094, 2))
    floor = tuple(rng.uniform(.20, .56, 2))
    peg = tuple(rng.uniform(.18, .40, 2))
    grip = (0., 0., 0.)
    bias = np.zeros((2, 3))
    if difficulty >= 2:
        grip = tuple(rng.uniform(-1., 1., 3) * [.00045, .00075, np.deg2rad(.65)])
    if difficulty >= 3:
        # 公共标定偏差和两块各自的定位偏差分开采样，不随控制步刷新。
        bias += rng.uniform(-1., 1., 3) * [.00065, .00065, np.deg2rad(.5)]
        bias += rng.uniform(-1., 1., (2, 3)) * [.00025, .00025, np.deg2rad(.4)]
    delta = np.zeros(2)
    if difficulty >= 4:
        # 保持平均摩擦不变。两条等宽支承带可使用不同覆层，各自系数限制在 0.10～0.74。
        span = np.minimum(np.array(floor)-.10, .74-np.array(floor))
        delta = rng.choice([-1, 1], 2)*rng.uniform(.45, 1., 2)*span
    return Conditions(masses, floor, peg, grip, tuple(map(tuple, bias)), tuple(delta))
