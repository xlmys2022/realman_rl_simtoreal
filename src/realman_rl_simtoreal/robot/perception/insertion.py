"""蓝色和青绿色侧块分开定位。输入仅为对齐的腕部 RGB-D 帧。"""
import numpy as np

from .rgbd import UprightCubeDetector

# OpenCV HSV。真机需根据两种表面重新标定。
SIDE_HSV = (((98, 100, 35), (121, 255, 255)), ((71, 100, 35), (94, 255, 255)))


def locate_sides(frame, edge, top_z, ranges=SIDE_HSV):
    """返回基座系中心、绕 Z 角和置信度。缺测的侧块单独返回 None。"""
    result = []
    for low, high in ranges:
        detector = UprightCubeDetector(edge_m=edge, hsv_low=low, hsv_high=high, minimum_pixels=100)
        found = detector.detect(frame, top_z_bounds_m=(top_z-.004, top_z+.004))
        # 只信任有充分顶面支持的观测。正方形边向有 90 度等价解。
        if found is None or found.confidence < .97 or found.pixels < 500:
            result.append(None)
            continue
        yaw = (found.yaw_rad + np.pi/4) % (np.pi/2) - np.pi/4
        result.append((found.position_m, yaw, found.confidence))
    return result
