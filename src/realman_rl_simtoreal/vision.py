"""对齐 RGB-D 帧、实测手眼变换、方块检测和静止定位。"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Literal, TYPE_CHECKING

import numpy as np

from . import DEFAULT_CALIBRATION, file_sha256
from .control import validate_transform
from .hardware import HardwareError

if TYPE_CHECKING:
    from .hardware.camera import RgbdSample
HsvTriplet = tuple[int, int, int]
HsvRange = tuple[HsvTriplet, HsvTriplet]


class CalibrationError(ValueError):
    """文件缺失或标定参数无效。"""


@dataclass(frozen=True)
class RealCalibration:
    path: Path
    hsv_path: Path
    hsv_ranges: tuple[HsvRange, ...]
    camera_parent: Literal["base", "flange", "tcp"]
    T_parent_color: np.ndarray
    T_flange_tcp: np.ndarray
    cube_edge_m: float
    camera_serial: str | None
    base_leveling: np.ndarray | None = None

    def checksum(self):
        """返回当前标定文件的内容校验值。"""
        return file_sha256(self.path)

    def camera_to_flange(self):
        """返回相机的实测安装变换，供仿真等需使用法兰外参的场景调用。"""
        if self.camera_parent == "base":
            raise CalibrationError("固定相机没有法兰外参")
        if self.camera_parent == "tcp":
            return self.T_flange_tcp @ self.T_parent_color
        return self.T_parent_color

    def camera_to_base(self, T_base_flange=None):
        """将彩色光学系变换到基座系，按现场标定校正视觉重建的水平基准。"""
        if self.camera_parent == "base":
            optical = self.T_parent_color
        else:
            if T_base_flange is None:
                raise CalibrationError("腕部相机定位需要同一时段的实机 T_base_flange")
            optical = T_base_flange @ self.camera_to_flange()
        return optical if self.base_leveling is None else self.base_leveling @ optical


def _read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise CalibrationError(f"无法读取标定文件 {path} · {exc}") from exc
    if not isinstance(data, dict):
        raise CalibrationError(f"{path} 的顶层必须是 JSON 对象")
    return data


def load_hsv(path):
    """读取现场 OpenCV HSV 区间并校验范围。"""
    path = Path(path)
    data = _read_json(path)
    if "hsv_ranges" in data:
        ranges = data["hsv_ranges"]
    else:
        ranges = [{"low": data.get("vision_hsv_low"), "high": data.get("vision_hsv_high")}]
    if not isinstance(ranges, list) or not ranges:
        raise CalibrationError(f"{path} 的 hsv_ranges 必须包含至少一个 HSV 区间")

    parsed = []
    for index, bounds in enumerate(ranges):
        if not isinstance(bounds, dict):
            raise CalibrationError(f"{path} 的 hsv_ranges[{index}] 必须包含 low 和 high")
        low, high = bounds.get("low"), bounds.get("high")
        if (
            not all(isinstance(v, list) and len(v) == 3 for v in (low, high))
            or not all(type(v) is int for v in low + high)
            or not all(0 <= a <= b <= limit for a, b, limit in zip(low, high, (179, 255, 255)))
        ):
            raise CalibrationError(f"{path} 的 hsv_ranges[{index}] 需要有效的 OpenCV HSV low/high")
        parsed.append((tuple(low), tuple(high)))
    return tuple(parsed)


def load_calibration(path=DEFAULT_CALIBRATION):
    """加载 HSV、手眼、TCP 和方块尺寸，所有实测量均须显式提供。"""
    path = Path(path).expanduser().resolve()
    data = _read_json(path)
    hand_eye = data.get("hand_eye")
    if hand_eye is not None and not isinstance(hand_eye, dict):
        raise CalibrationError(f"{path} 的 hand_eye 必须是 JSON 对象")
    hand_eye = hand_eye or {}
    required = {
        "hsv_file": data.get("hsv_file"),
        "hand_eye.parent_frame": hand_eye.get("parent_frame"),
        "hand_eye.T_parent_color": hand_eye.get("T_parent_color"),
        "T_flange_tcp": data.get("T_flange_tcp"),
        "cube_edge_m": data.get("cube_edge_m"),
    }
    missing = [key for key, value in required.items() if value is None]
    if missing:
        raise CalibrationError(f"{path} 缺少真机标定参数 · {', '.join(missing)}")
    if not isinstance(data["hsv_file"], str) or not data["hsv_file"].strip():
        raise CalibrationError(f"{path} 的 hsv_file 必须是 HSV JSON 的路径")
    hsv_path = (path.parent / data["hsv_file"]).resolve()
    parent = hand_eye["parent_frame"]
    if parent not in ("base", "flange", "tcp"):
        raise CalibrationError(f"{path} 的 hand_eye.parent_frame 必须为 base、flange 或 tcp")
    edge = data["cube_edge_m"]
    if type(edge) not in (int, float) or not 0.005 <= edge <= 0.1:
        raise CalibrationError(f"{path} 的 cube_edge_m 必须为检测器支持的 0.005–0.100 m 实测边长")
    serial = data.get("camera_serial")
    if serial is not None and (not isinstance(serial, str) or not serial.strip()):
        raise CalibrationError(f"{path} 的 camera_serial 必须为相机序列号字符串")
    try:
        hand_eye_transform = validate_transform(hand_eye["T_parent_color"], "hand_eye.T_parent_color")
        tcp_transform = validate_transform(data["T_flange_tcp"], "T_flange_tcp")
        leveling = data.get("base_leveling")
        if leveling is not None:
            leveling = validate_transform(leveling, "base_leveling")
    except ValueError as exc:
        raise CalibrationError(f"{path} · {exc}") from exc
    return RealCalibration(
        path, hsv_path, load_hsv(hsv_path), parent, hand_eye_transform, tcp_transform, float(edge), serial, leveling
    )


@dataclass(frozen=True)
class RgbdFrame:
    """对齐的 RGB uint8 和相机光轴 Z 深度（m）。

    intrinsics 为像素内参，camera_to_base 为 4×4 刚体变换，timestamp 单位为秒。
    distortion 可携带镜头畸变系数。
    """

    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: np.ndarray
    camera_to_base: np.ndarray
    timestamp: float
    distortion: tuple = ()

    def __post_init__(self):
        h, w = self.depth_m.shape
        if self.rgb.shape != (h, w, 3) or self.rgb.dtype != np.uint8:
            raise ValueError('Aligned RGB uint8 and metric optical-Z depth are required')
        if self.intrinsics.shape != (3, 3) or self.camera_to_base.shape != (4, 4):
            raise ValueError('Calibrated 3x3 intrinsics and 4x4 camera-to-base transform required')
        if not np.isfinite(self.intrinsics).all() or not np.isfinite(self.camera_to_base).all():
            raise ValueError('Finite camera calibration required')
        if min(self.intrinsics[0, 0], self.intrinsics[1, 1]) <= 0 or not np.isfinite(self.timestamp):
            raise ValueError('Positive focal lengths and finite capture time required')
        rotation = self.camera_to_base[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1):
            raise ValueError('Camera extrinsics must be a rigid rotation')
        if not np.allclose(self.camera_to_base[3], [0, 0, 0, 1]):
            raise ValueError('Invalid homogeneous transform')


@dataclass(frozen=True)
class CubeMeasurement:
    """基座系物体中心（m）、表面法向、检测置信度、像素统计和采样时间。"""

    position_m: np.ndarray
    normal: np.ndarray
    confidence: float
    pixels: int
    centroid_px: tuple
    timestamp: float
    yaw_rad: float | None = None


def orange_mask(rgb, low=(3, 175, 50), high=(25, 255, 255)):
    """按 OpenCV HSV 通道范围分割 RGB 图像，返回 uint8 二值掩膜。"""
    import cv2

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected RGB uint8 image')
    lower = np.asarray(low)
    upper = np.asarray(high)
    if (
        lower.shape != (3,)
        or upper.shape != (3,)
        or not np.isfinite([lower, upper]).all()
        or np.any(lower < 0)
        or np.any(upper > [179, 255, 255])
        or np.any(lower > upper)
        or np.any(lower != lower.astype(int))
        or np.any(upper != upper.astype(int))
    ):
        raise ValueError('Invalid HSV thresholds')
    lower = lower.astype(np.uint8)
    upper = upper.astype(np.uint8)
    return cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), lower, upper)


def backproject(frame, pixels_xy):
    """将像素 (u, v) 和沿光轴的米制深度反投影为机械臂基座系三维点。"""
    import cv2

    pixels = np.asarray(pixels_xy, dtype=float).reshape(-1, 2)
    uv = np.rint(pixels).astype(int)
    h, w = frame.depth_m.shape
    if np.any(uv < 0) or np.any(uv[:, 0] >= w) or np.any(uv[:, 1] >= h):
        raise ValueError('Pixels outside aligned images')
    depth = frame.depth_m[uv[:, 1], uv[:, 0]].astype(float)
    rays = cv2.undistortPoints(
        pixels.reshape(-1, 1, 2), frame.intrinsics, np.asarray(frame.distortion) if frame.distortion else None
    ).reshape(-1, 2)
    # 去畸变后得到 Z=1 的归一化射线，乘光轴深度得到米制相机坐标，再应用外参。
    camera = np.c_[rays * depth[:, None], depth]
    return camera @ frame.camera_to_base[:3, :3].T + frame.camera_to_base[:3, 3]


class OrangeCubeDetector:
    """使用 edge_m 指定的边长、HSV 阈值和最小连通域像素数检测直立立方体。

    可由 hsv_ranges 提供多个 HSV 区间，支持色相跨过 179/0。
    detect 结合最大连通域和米制点云估计表面和中心。mask 保存最新候选连通域。
    """

    def __init__(
        self,
        *,
        edge_m=0.02,
        hsv_low=(3, 175, 50),
        hsv_high=(25, 255, 255),
        minimum_pixels=8,
        hsv_ranges=None,
        compensate_tilt=False,
    ):
        if not 0.005 <= edge_m <= 0.1 or minimum_pixels < 4:
            raise ValueError('Invalid cube or component size')
        self.edge_m = edge_m
        self.low = tuple(hsv_low)
        self.high = tuple(hsv_high)
        self.minimum_pixels = minimum_pixels
        self.hsv_ranges = None if hsv_ranges is None else tuple(hsv_ranges)
        self.compensate_tilt = compensate_tilt
        if self.hsv_ranges == ():
            raise ValueError('At least one HSV range is required')
        self.mask = None

    def _component(self, frame):
        """返回最大 HSV 连通域的像素和图像质心。"""
        ranges = iter(self.hsv_ranges or ((self.low, self.high),))
        low, high = next(ranges)
        mask = orange_mask(frame.rgb, low, high)
        for low, high in ranges:
            mask |= orange_mask(frame.rgb, low, high)
        return self._largest_component(mask)

    def _largest_component(self, mask):
        import cv2

        self.hsv_mask = mask
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        self.mask = np.zeros_like(mask)
        if n <= 1:
            return None
        which = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        selected = labels == which
        self.mask[selected] = 255
        v, u = np.nonzero(selected)
        if len(u) < self.minimum_pixels:
            return None
        return v, u, tuple(centroids[which])

    def detect(self, frame):
        """从一帧对齐 RGB-D 估计立方体中心、法向和置信度。"""
        component = self._component(frame)
        if component is None:
            return None
        v, u, centroid = component
        points = backproject(frame, np.c_[u, v])
        depth = frame.depth_m[v, u]
        valid = np.isfinite(points).all(axis=1) & np.isfinite(depth) & (depth > 0.02) & (depth < 3.0)
        points = points[valid]
        if len(points) < self.minimum_pixels:
            return None
        # 利用测量深度中位数剔除轮廓混合像素及背景，再从剩余点估计顶面。
        median_depth = float(np.median(depth[valid]))
        points = points[np.abs(depth[valid] - median_depth) < self.edge_m * 2]
        if len(points) < self.minimum_pixels:
            return None
        top = float(np.percentile(points[:, 2], 90))
        points = points[points[:, 2] > top - self.edge_m * 0.95]
        if len(points) < self.minimum_pixels:
            return None
        low, high = np.percentile(points[:, :2], [1, 99], axis=0)
        if np.any(high - low > self.edge_m * 1.5):
            return None
        # 夹指会遮挡连通域。用靠近镜头的可见面与已知边长恢复中心。
        camera = frame.camera_to_base[:3, 3]
        side = np.sign(camera[:2] - np.median(points[:, :2], axis=0))
        xy = np.where(side >= 0, high - self.edge_m / 2, low + self.edge_m / 2)
        position = np.r_[xy, top - self.edge_m / 2]
        surface = points[points[:, 2] > top - 0.0015]
        normal = np.array([0.0, 0.0, 1.0])
        plane_confidence = 0.5
        if len(surface) >= 6:
            _, singular, vectors = np.linalg.svd(surface - surface.mean(axis=0), full_matrices=False)
            if singular[1] > 1e-5:
                fitted = vectors[-1]
                if fitted[2] < 0:
                    fitted = -fitted
                if fitted[2] > 0.85:
                    normal = fitted
                    plane_confidence = 1.0
        if self.compensate_tilt and 0.90 < normal[2] < 0.998:
            # 夹持时拟合法向的 Z 分量曾降到约 0.94。此时继续用测得的顶面重算
            # 近侧面边界，避免切回水平估计时方块中心突然跳变。
            axis_x = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
            axis_x /= np.linalg.norm(axis_x)
            basis = np.column_stack((axis_x, np.cross(normal, axis_x), normal))
            aligned = points @ basis
            low, high = np.percentile(aligned[:, :2], [1, 99], axis=0)
            if np.all(high - low <= self.edge_m * 1.5):
                near_positive = (camera @ basis)[:2] >= np.median(aligned[:, :2], axis=0)
                center_xy = np.where(near_positive, high - self.edge_m / 2, low + self.edge_m / 2)
                position = basis @ np.r_[center_xy, np.percentile(aligned[:, 2], 90) - self.edge_m / 2]
        confidence = float(min(1.0, len(points) / 40) * (0.7 + 0.3 * plane_confidence))
        return CubeMeasurement(position, normal, confidence, len(points), centroid, frame.timestamp)


class UprightCubeDetector(OrangeCubeDetector):
    """由基座系顶面估计正立方块，支持桌面内旋转和斜视。"""

    def _insertion_rectangle(self, frame, uv, top_z, color=None):
        """分离同色侧壁。深度有孔洞时，完整色块也须通过同一组顶面几何检查。"""
        import cv2

        surface = np.zeros_like(self.mask)
        surface[uv[:, 1], uv[:, 0]] = 255
        surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        fits = []
        for name, mask, size in (('top', surface, 3), ('color', self.mask if color is None else color, 5)):
            clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
            contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            outline = _project_top(frame, max(contours, key=cv2.contourArea), top_z)
            if outline is None:
                continue
            outline = outline.astype(np.float32)
            rect = cv2.minAreaRect(outline)
            w, h = rect[1]
            fill = cv2.contourArea(outline) / max(w * h, 1e-12)
            error = max(abs(w - self.edge_m), abs(h - self.edge_m))
            self.diagnostics[name] = dict(size_mm=[round(w * 1000, 2), round(h * 1000, 2)], fill=round(fill, 3))
            if error <= 0.10 * self.edge_m and fill >= 0.8:
                fits.append((error, name, rect))
        if not fits:
            return None
        _, self.diagnostics['fit'], rect = min(fits, key=lambda x: x[0])
        return rect

    def detect_side(self, frame, mask, exclude, top_z, height):
        """真机插入。深度只验证局部高度及分离侧壁，XY 由 RGB 射线与物理顶面求交。"""
        import cv2

        def reject(reason, detail):
            stats.update(reason=reason, detail=detail)
            return None

        component = self._largest_component(mask)
        self.diagnostics = stats = dict(hsv_px=cv2.countNonZero(mask), component_px=cv2.countNonZero(self.mask))
        if component is None:
            return reject('HSV 连通域不足', f"最大连通域 {stats['component_px']}/{self.minimum_pixels} px")
        v, u, centroid = component
        valid = np.isfinite(frame.depth_m) & (frame.depth_m > .02) & (frame.depth_m < 3.)
        stats['depth_px'] = int(valid[v, u].sum())
        # 离 HSV 边缘较远的区域用于测高，避免边缘混合深度和同色侧壁。
        dist = cv2.distanceTransform(self.mask, cv2.DIST_L2, 5)
        core = dist >= .5 * dist.max()
        if np.count_nonzero(core & valid) < .5 * np.count_nonzero(core):
            return reject('有效深度不足', f"{stats['depth_px']}/{len(u)} px 有深度，中心区缺测过半")
        # 在随目标图像尺寸变化的环带内取裸桌面中位数，排除两侧块，不拟合或更新运动桌高。
        radius = np.sqrt(len(u))
        y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
        r2 = (x - centroid[0])**2 + (y - centroid[1])**2
        ring = (r2 >= (.85 * radius)**2) & (r2 <= (1.3 * radius)**2) & (exclude == 0)
        ry, rx = np.nonzero(ring & valid)
        if len(rx) < max(self.minimum_pixels, .5 * np.count_nonzero(ring)):
            return reject('局部桌面缺测', f'邻域有效深度 {len(rx)} px')
        desk = backproject(frame, np.c_[rx, ry])[:, 2]
        table = np.median(desk)
        uv = np.c_[u, v][valid[v, u]]
        z = backproject(frame, uv)[:, 2]
        interior = z[core[uv[:, 1], uv[:, 0]]]
        measured = np.median(interior)
        scatter = max(np.median(abs(desk - table)), np.median(abs(interior - measured)))
        stats.update(table_z_mm=float(table * 1000), top_z_mm=float(measured * 1000),
                     height_mm=float((measured - table) * 1000), mad_mm=float(scatter * 1000))
        if scatter > .006:
            return reject('局部深度离散过大', f'桌面或块中心 MAD {scatter*1000:.1f} mm')
        tolerance = np.clip(3 * scatter, .006, .008)
        if abs(measured - table - height) > tolerance:
            return reject('相对顶面高度不符', f'实测 {(measured-table)*1000:.1f} mm，预期 '
                          f'{height*1000:g} ±{tolerance*1000:.1f} mm')

        # 深度边缘有混合像素。用可靠顶面亮度排除暗侧壁，仅用邻近且有深度支持的高光补全轮廓。
        surface = uv[abs(z - measured) <= np.clip(3 * scatter, .0015, .008)]
        stats['top_px'] = len(surface)
        value = frame.rgb.max(axis=2)
        brightness = np.median(value[surface[:, 1], surface[:, 0]])
        color = self.mask.copy()
        color[value < .9 * brightness] = 0
        near = cv2.dilate(self.mask, np.ones((2 * int(radius / 4) + 1,) * 2, np.uint8))
        hy, hx = np.nonzero((near != 0) & (exclude == 0) & valid & (value >= brightness))
        if len(hx):
            # 只补局部亮斑，边缘混合深度必须仍落在靠近顶面的上三分之一。
            highlight = abs(backproject(frame, np.c_[hx, hy])[:, 2] - measured) <= height / 3
            color[hy[highlight], hx[highlight]] = 255
        color = cv2.morphologyEx(color, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        rect = self._insertion_rectangle(frame, surface, top_z, color)
        if rect is None:
            return reject('轮廓尺寸或填充不符', self._rectangle_detail())
        xy, _, angle = rect
        center = np.r_[xy, measured - height / 2]
        return CubeMeasurement(center, np.array([0., 0., 1.]), stats[stats['fit']]['fill'],
                               len(surface), centroid, frame.timestamp, float(np.deg2rad(angle)))

    def _rectangle_detail(self):
        dimensions = []
        for key, label in (('top', '顶面'), ('color', '色块')):
            if key in self.diagnostics:
                w, h = self.diagnostics[key]['size_mm']
                dimensions.append(f"{label} {w:g}×{h:g} mm，填充 {self.diagnostics[key]['fill']:.0%}")
        if not dimensions:
            return '清理后无可投影的连通轮廓'
        dimensions.append(f'要求 {self.edge_m*1000:g} mm ±10%，填充至少 80%')
        return '，'.join(dimensions)

    def detect(self, frame, *, top_z_bounds_m=None, height_m=None):
        import cv2

        def reject(reason, detail):
            stats.update(reason=reason, detail=detail)
            return None

        component = self._component(frame)
        self.diagnostics = stats = dict(hsv_px=cv2.countNonZero(self.hsv_mask),
                                        component_px=cv2.countNonZero(self.mask))
        if component is None:
            return reject('HSV 连通域不足', f"总计 {stats['hsv_px']} px，最大连通域 "
                                       f"{stats['component_px']}/{self.minimum_pixels} px")
        v, u, centroid = component
        depth = frame.depth_m[v, u]
        valid = np.isfinite(depth) & (depth > 0.02) & (depth < 3.0)
        stats['depth_px'] = int(valid.sum())
        if stats['depth_px'] < self.minimum_pixels:
            return reject('有效深度不足', f"{stats['depth_px']}/{len(u)} px 有深度，至少需 {self.minimum_pixels} px")
        # 排除轮廓处误对齐的远处深度，再在基座 Z 轴寻找水平面的稠密支持。
        median = np.median(depth[valid])
        valid &= abs(depth - median) < 2 * self.edge_m
        uv = np.c_[u[valid], v[valid]]
        if len(uv) < self.minimum_pixels:
            return reject('深度离群点过多', f'去除离群点后 {len(uv)}/{self.minimum_pixels} px')
        points = backproject(frame, uv)
        min_support = max(self.minimum_pixels, 0.17 * len(points))
        if top_z_bounds_m is not None:
            low, high = top_z_bounds_m
            inside = (points[:, 2] >= low) & (points[:, 2] <= high)
            stats['height_px'] = int(inside.sum())
            stats['median_z_mm'] = round(float(np.median(points[:, 2])) * 1000, 2)
            points, uv = points[inside], uv[inside]
            if len(points) < self.minimum_pixels:
                return reject('顶面高度范围内点数不足', f"{len(points)}/{self.minimum_pixels} px，"
                              f"色块 Z 中位数 {stats['median_z_mm']} mm，预期顶面 {low*1000:.1f}～{high*1000:.1f} mm")
        band = max(0.0015, 0.08 * self.edge_m)
        heights = np.sort(points[:, 2])
        end = np.searchsorted(heights, heights + 2 * band, side='right')
        counts = end - np.arange(len(heights))
        strong = np.flatnonzero(counts >= max(min_support, 0.75 * np.max(counts)))
        if not len(strong):
            return reject('顶面深度不集中', f'最密高度层 {counts.max()} px，至少需 {int(np.ceil(min_support))} px')
        # 选高处有充分支持的薄层，减少把侧面下部误作水平顶面的情况。
        above = heights[strong[-1]]
        top = points[(points[:, 2] >= above) & (points[:, 2] <= above + 2 * band)]
        stats['top_px'] = len(top)
        height = self.edge_m if height_m is None else height_m
        if height_m is not None and top_z_bounds_m is not None:
            if len(top) < 0.4 * len(u):
                return reject('顶面覆盖不足', f'{len(top)}/{len(u)} px，要求至少 40%')
            # 用实测高度筛出顶面像素，再按已知平面投影，避免斜视时把侧壁也摊到顶面。
            surface = uv[points[:, 2] >= np.median(heights) - band / 2]
            rect = self._insertion_rectangle(frame, surface, np.mean(top_z_bounds_m))
            if rect is None:
                if not ('top' in stats or 'color' in stats):
                    return reject('无法提取顶面轮廓', '清理后无可投影的连通轮廓')
                return reject('轮廓尺寸或填充不符', self._rectangle_detail())
            xy, sides, angle_deg = rect
        else:
            xy, sides, angle_deg = cv2.minAreaRect(top[:, :2].astype(np.float32))
        # 斜视或遮挡导致有效顶面太窄时保留 HSV Mask，不输出未经几何约束的位置。
        if min(sides) < 0.55 * self.edge_m or max(sides) > 1.30 * self.edge_m:
            return reject('顶面尺寸不符', f'{sides[0]*1000:.1f}×{sides[1]*1000:.1f} mm')
        center = np.r_[xy, np.median(top[:, 2]) - height / 2]
        confidence = min(1.0, len(top) / 40) * min(1.0, min(sides) / (0.85 * self.edge_m))
        return CubeMeasurement(
            center,
            np.array([0.0, 0.0, 1.0]),
            float(confidence),
            len(top),
            centroid,
            frame.timestamp,
            float(np.deg2rad(angle_deg)),
        )


class VisualTracker:
    """用 detector 更新基座系位置和差分速度，timeout（秒）限制估计的新鲜度。

    update 接收单帧，state 按当前时间输出估计、可见性和失效标记。reset 清空回合历史。
    """

    def __init__(self, detector, *, timeout=0.25):
        self.detector = detector
        self.timeout = timeout
        self.reset()

    def reset(self):
        self.measurement = None
        self.velocity = np.zeros(3)
        self.last_capture = None
        self.visible = False

    def update(self, frame):
        """检测新帧，以连续有效观测的时间差计算速度并平滑。"""
        found = self.detector.detect(frame)
        self.last_capture = frame.timestamp
        self.visible = found is not None
        if found is not None:
            if self.measurement is not None:
                dt = found.timestamp - self.measurement.timestamp
                if dt <= 0:
                    raise ValueError('Camera timestamps must increase')
                raw = (found.position_m - self.measurement.position_m) / dt
                self.velocity = 0.25 * raw + 0.75 * self.velocity
            self.measurement = found
        return found

    def state(self, now):
        """返回当前基座系目标估计，尚未捕获目标时抛出 ValueError。"""
        if self.measurement is None:
            raise ValueError('Vision target not detected at observation pose')
        m = self.measurement
        age = max(0.0, float(now - m.timestamp))
        # Stale state is flagged. It is not attached to the TCP or replaced by
        # a simulator pose. The environment stops after the bounded timeout.
        return dict(
            position_m=m.position_m.copy(),
            velocity_m_s=self.velocity.copy(),
            normal=m.normal.copy(),
            confidence=m.confidence if self.visible else 0.0,
            visible=self.visible,
            age=age,
            expired=age > self.timeout,
            pixels=m.pixels,
            centroid_px=m.centroid_px,
        )


def _project_top(frame, contour, top_z_m):
    import cv2

    distortion = np.asarray(frame.distortion) if frame.distortion else None
    rays = cv2.undistortPoints(contour.astype(np.float64), frame.intrinsics, distortion).reshape(-1, 2)
    optical = frame.camera_to_base
    rays_base = np.c_[rays, np.ones(len(rays))] @ optical[:3, :3].T
    if not np.isfinite(top_z_m) or top_z_m >= optical[2, 3] or np.any(rays_base[:, 2] >= -1e-6):
        return None
    distance = (top_z_m - optical[2, 3]) / rays_base[:, 2]
    return optical[:2, 3] + distance[:, None] * rays_base[:, :2]


def cube_outline_yaw(frame, mask, top_z_m, edge_m):
    """将 HSV 外轮廓投到实测顶面，用四边共同确定固定俯视的对夹方向。"""
    import cv2

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    # 平直边上的小角点会被栅格噪声分成多段，拟合后同时核对轮廓面积与米制尺寸。
    polygon = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
    if len(polygon) != 4 or not cv2.isContourConvex(polygon):
        return None
    area = cv2.contourArea(contour)
    if not 0.8 * area <= cv2.contourArea(polygon) <= 1.2 * area:
        return None

    xy = _project_top(frame, polygon, top_z_m)
    if xy is None:
        return None
    sides = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(sides, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths < 0.70 * edge_m) or np.any(lengths > 1.30 * edge_m):
        return None
    # 四条边相隔约 90°，乘四后做圆均值可避开角度折返。边方向分散时拒绝这一帧。
    angles = np.arctan2(sides[:, 1], sides[:, 0])
    direction = np.mean(np.exp(4j * angles))
    if abs(direction) < 0.92:
        return None
    return float(np.angle(direction) / 4)


@dataclass(frozen=True)
class CubeObservation:
    sample: RgbdSample
    T_base_color: np.ndarray
    mask: np.ndarray
    tracking: dict | None
    arm_timestamps_s: tuple[float, float] | None
    T_base_flange: np.ndarray | None = None
    T_base_tcp: np.ndarray | None = None
    controller_pose_m_rad: np.ndarray | None = None
    yaw_rad: float | None = None


@dataclass(frozen=True)
class StationaryCube:
    """一批静止腕部图像的方块中心、各帧边方向和采样姿态。"""

    center_m: np.ndarray
    yaw_rad: tuple[float, ...]
    T_base_tcp: np.ndarray
    detections: int
    frames: int
    spread_m: float
    last_observation: CubeObservation | None = None


class RealCubeLocalizer:
    """静止腕部或固定外置相机的只读定位。状态失效时清空跟踪。"""

    def __init__(self, calibration: RealCalibration, *, max_pose_window_s=0.25, timeout_s=0.25, outline_yaw=False):
        if not isfinite(max_pose_window_s) or max_pose_window_s <= 0:
            raise ValueError("机械臂与相机的最大配对时间窗必须为有限正数")
        if not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("视觉时限必须为有限正数")
        self.calibration = calibration
        self.max_pose_window_s = max_pose_window_s
        self.detector = UprightCubeDetector(edge_m=calibration.cube_edge_m, hsv_ranges=calibration.hsv_ranges)
        self.tracker = VisualTracker(self.detector, timeout=timeout_s)
        self.outline_yaw = outline_yaw

    def _capture_wrist(self, camera, arm):
        if arm is None:
            raise HardwareError("腕部定位需要只读连接机械臂")
        before = arm.read_state()
        if any(before.error_codes):
            raise HardwareError(f"采集前机械臂报错 · {before.error_codes}")
        sample = camera.capture(fresh=True)
        # 主机同域的曝光时间可用于检查 SDK 中途返回的旧帧。
        while (
            sample.timing.host_capture_interval_s is not None
            and sample.timing.host_capture_interval_s[0] < before.request_end_s
            and sample.timing.host_received_s - before.request_start_s < self.max_pose_window_s
        ):
            sample = camera.capture()
        after = arm.read_state()
        if any(after.error_codes):
            raise HardwareError(f"采集后机械臂报错 · {after.error_codes}")
        interval = sample.timing.host_capture_interval_s
        if interval is None:
            # 设备硬件时钟无法与主机直接比较，此时按新帧收包时间夹取静止姿态。
            interval = (sample.timing.host_received_s,) * 2
        if (
            after.request_end_s - before.request_start_s > self.max_pose_window_s
            or not before.request_end_s <= interval[0] <= interval[1] <= after.request_start_s
        ):
            raise HardwareError("腕部曝光与机械臂采样未落在允许的时间窗内")
        if np.max(np.abs(after.joint_deg - before.joint_deg)) > 0.05:
            raise HardwareError("腕部采样期间关节变化超过 0.05°，请待机械臂静止后复测")
        return sample, before, (before.timestamp_s, after.timestamp_s)

    def wrist_frame(self, camera, arm):
        """复用静止曝光与本体配对，允许双侧块检测独立使用同一张对齐帧。"""
        if camera.info.get('serial') != self.calibration.camera_serial:
            raise HardwareError('腕部相机与手眼标定序列号不匹配')
        sample, state, _ = self._capture_wrist(camera, arm)
        frame = sample.to_frame(self.calibration.camera_to_base(state.T_base_flange))
        if monotonic() - frame.timestamp > self.tracker.timeout:
            raise HardwareError('腕部采样帧过期')
        return frame, state

    def capture(self, camera, arm=None):
        try:
            serial = self.calibration.camera_serial
            if serial is not None and (camera.info is None or camera.info.get("serial") != serial):
                raise HardwareError(f"RealSense 序列号和标定不匹配 · 需要 {serial}")
            if self.calibration.camera_parent == "base":
                sample, arm_state, arm_times = camera.capture(), None, None
            else:
                sample, arm_state, arm_times = self._capture_wrist(camera, arm)
            flange = arm_state.T_base_flange if arm_state is not None else None
            extrinsics = self.calibration.camera_to_base(flange)
            frame = sample.to_frame(extrinsics)
            interval = sample.timing.host_capture_interval_s
            oldest = min(frame.timestamp, interval[0]) if interval is not None else frame.timestamp
            if interval is not None and interval[1] > frame.timestamp + 0.005:
                raise HardwareError("RealSense 曝光时钟超前于收包时间，请检查设备时间域")
            if monotonic() - oldest > self.tracker.timeout:
                raise HardwareError("RGB-D 帧超出视觉时限")
            found = self.tracker.update(frame)
            now = monotonic()
            tracking = self.tracker.state(now) if found is not None else None
            if now - oldest > self.tracker.timeout:
                self.tracker.reset()
                tracking = None
            yaw = found.yaw_rad if tracking is not None else None
            if tracking is not None and self.outline_yaw:
                edge = self.calibration.cube_edge_m
                yaw = cube_outline_yaw(frame, self.detector.mask, found.position_m[2] + edge / 2, edge)
            return CubeObservation(
                sample,
                extrinsics,
                self.detector.mask,
                tracking,
                arm_times,
                flange,
                flange @ self.calibration.T_flange_tcp if flange is not None else None,
                arm_state.controller_pose_m_rad if arm_state is not None else None,
                yaw,
            )
        except (HardwareError, ValueError):
            self.tracker.reset()
            raise

    def estimate_stationary(
        self, camera, arm, *, max_spread_m, frames=8, min_detections=5, require_yaw=True, max_frames=None
    ):
        """在采集预算内等待通过检查的静止样本窗口。"""
        max_frames = frames if max_frames is None else max_frames
        if (
            type(frames) is not int
            or type(min_detections) is not int
            or not 3 <= min_detections <= frames <= 100
            or type(max_frames) is not int
            or not frames <= max_frames <= 100
            or not isfinite(max_spread_m)
            or max_spread_m <= 0
        ):
            raise ValueError("静止定位需要有效的采集帧数、至少三帧检测和有限正数的中心离散限值")
        self.tracker.reset()
        observations = deque(maxlen=frames)
        failure = "未取得完整静止定位窗口"
        for frame_index in range(max_frames):
            latest = self.capture(camera, arm)
            tcp = latest.T_base_tcp
            if frame_index == 0:
                anchor = tcp
            if (
                tcp is None
                or np.linalg.norm(tcp[:3, 3] - anchor[:3, 3]) > 0.001
                or not np.allclose(tcp[:3, :3], anchor[:3, :3], atol=0.003, rtol=0)
            ):
                raise HardwareError("批量定位期间 TCP 不静止")
            observations.append(latest)
            if len(observations) < frames:
                continue
            accepted = [
                row
                for row in observations
                if row.tracking is not None and (row.yaw_rad is not None or not require_yaw)
            ]
            if len(accepted) < min_detections:
                fields = "中心和边方向" if require_yaw else "中心"
                failure = f"静止批次仅有 {len(accepted)}/{frames} 帧提供{fields}"
                continue
            positions = np.asarray([row.tracking["position_m"] for row in accepted])
            center = np.median(positions, axis=0)
            spread = float(np.max(np.linalg.norm(positions - center, axis=1)))
            if not np.isfinite(spread) or spread > max_spread_m:
                failure = f"静止方块定位离散程度超限 · {spread * 1000:.2f} mm（限值 {max_spread_m * 1000:g} mm）"
                continue
            return StationaryCube(
                center,
                tuple(row.yaw_rad for row in accepted if row.yaw_rad is not None),
                tcp,
                len(accepted),
                frames,
                spread,
                latest,
            )
        detail = f" · {max_frames} 帧内无通过的连续 {frames} 帧窗口" if max_frames > frames else ""
        raise HardwareError(failure + detail)
