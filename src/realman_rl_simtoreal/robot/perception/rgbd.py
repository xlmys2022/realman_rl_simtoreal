"""根据对齐的 RGB-D 图像、相机内参和外参估计有色立方体的位置。

仿真与相机测量共用 RgbdFrame，检测和跟踪仅消费传感器数据与物体尺寸先验。
"""
from dataclasses import dataclass
import numpy as np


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
        h,w=self.depth_m.shape
        if self.rgb.shape!=(h,w,3) or self.rgb.dtype!=np.uint8:
            raise ValueError('Aligned RGB uint8 and metric optical-Z depth are required')
        if self.intrinsics.shape!=(3,3) or self.camera_to_base.shape!=(4,4):
            raise ValueError('Calibrated 3x3 intrinsics and 4x4 camera-to-base transform required')
        if not np.isfinite(self.intrinsics).all() or not np.isfinite(self.camera_to_base).all():
            raise ValueError('Finite camera calibration required')
        if min(self.intrinsics[0,0],self.intrinsics[1,1])<=0 or not np.isfinite(self.timestamp):
            raise ValueError('Positive focal lengths and finite capture time required')
        rotation=self.camera_to_base[:3,:3]
        if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rotation),1):
            raise ValueError('Camera extrinsics must be a rigid rotation')
        if not np.allclose(self.camera_to_base[3],[0,0,0,1]):raise ValueError('Invalid homogeneous transform')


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


def orange_mask(rgb,low=(3,175,50),high=(25,255,255)):
    """按 OpenCV HSV 通道范围分割 RGB 图像，返回 uint8 二值掩膜。"""
    import cv2
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError('Expected RGB uint8 image')
    lower=np.asarray(low);upper=np.asarray(high)
    if (lower.shape!=(3,) or upper.shape!=(3,) or not np.isfinite([lower,upper]).all()
            or np.any(lower<0) or np.any(upper>[179,255,255]) or np.any(lower>upper)
            or np.any(lower!=lower.astype(int)) or np.any(upper!=upper.astype(int))):raise ValueError('Invalid HSV thresholds')
    lower=lower.astype(np.uint8);upper=upper.astype(np.uint8)
    return cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),lower,upper)


def backproject(frame,pixels_xy):
    """将像素 (u, v) 和沿光轴的米制深度反投影为机械臂基座系三维点。"""
    import cv2
    pixels=np.asarray(pixels_xy,dtype=float).reshape(-1,2)
    uv=np.rint(pixels).astype(int);h,w=frame.depth_m.shape
    if np.any(uv<0) or np.any(uv[:,0]>=w) or np.any(uv[:,1]>=h):raise ValueError('Pixels outside aligned images')
    depth=frame.depth_m[uv[:,1],uv[:,0]].astype(float)
    rays=cv2.undistortPoints(pixels.reshape(-1,1,2),frame.intrinsics,np.asarray(frame.distortion) if frame.distortion else None).reshape(-1,2)
    # 去畸变后得到 Z=1 的归一化射线，乘光轴深度得到米制相机坐标，再应用外参。
    camera=np.c_[rays*depth[:,None],depth]
    return camera@frame.camera_to_base[:3,:3].T+frame.camera_to_base[:3,3]


class OrangeCubeDetector:
    """使用 edge_m 指定的边长、HSV 阈值和最小连通域像素数检测直立立方体。

    可由 hsv_ranges 提供多个 HSV 区间，支持色相跨过 179/0。
    detect 结合最大连通域和米制点云估计表面和中心。mask 保存最新候选连通域。
    """
    def __init__(self,*,edge_m=.02,hsv_low=(3,175,50),hsv_high=(25,255,255),minimum_pixels=8,
                 hsv_ranges=None,compensate_tilt=False):
        if not .005<=edge_m<=.1 or minimum_pixels<4:raise ValueError('Invalid cube or component size')
        self.edge_m=edge_m;self.low=tuple(hsv_low);self.high=tuple(hsv_high);self.minimum_pixels=minimum_pixels
        self.hsv_ranges = None if hsv_ranges is None else tuple(hsv_ranges)
        self.compensate_tilt = compensate_tilt
        if self.hsv_ranges == ():
            raise ValueError('At least one HSV range is required')
        self.mask=None

    def _component(self, frame):
        """返回最大 HSV 连通域的像素和图像质心。"""
        import cv2
        ranges = iter(self.hsv_ranges or ((self.low, self.high),))
        low, high = next(ranges)
        mask = orange_mask(frame.rgb, low, high)
        for low, high in ranges:
            mask |= orange_mask(frame.rgb, low, high)
        n,labels,stats,centroids=cv2.connectedComponentsWithStats(mask)
        self.mask=np.zeros_like(mask)
        if n<=1:return None
        which=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
        selected=labels==which;self.mask[selected]=255
        v,u=np.nonzero(selected)
        if len(u)<self.minimum_pixels:return None
        return v, u, tuple(centroids[which])

    def detect(self,frame):
        """从一帧对齐 RGB-D 估计立方体中心、法向和置信度。"""
        component = self._component(frame)
        if component is None:
            return None
        v, u, centroid = component
        points=backproject(frame,np.c_[u,v]);depth=frame.depth_m[v,u]
        valid=np.isfinite(points).all(axis=1)&np.isfinite(depth)&(depth>.02)&(depth<3.)
        points=points[valid]
        if len(points)<self.minimum_pixels:return None
        # 利用测量深度中位数剔除轮廓混合像素及背景，再从剩余点估计顶面。
        median_depth=float(np.median(depth[valid]))
        points=points[np.abs(depth[valid]-median_depth)<self.edge_m*2]
        if len(points)<self.minimum_pixels:return None
        top=float(np.percentile(points[:,2],90))
        points=points[points[:,2]>top-self.edge_m*.95]
        if len(points)<self.minimum_pixels:return None
        low,high=np.percentile(points[:,:2],[1,99],axis=0)
        if np.any(high-low>self.edge_m*1.5):return None
        # 夹指会遮挡连通域。用靠近镜头的可见面与已知边长恢复中心。
        camera=frame.camera_to_base[:3,3]
        side=np.sign(camera[:2]-np.median(points[:,:2],axis=0))
        xy=np.where(side>=0,high-self.edge_m/2,low+self.edge_m/2)
        position=np.r_[xy,top-self.edge_m/2]
        surface=points[points[:,2]>top-.0015]
        normal=np.array([0.,0.,1.]);plane_confidence=.5
        if len(surface)>=6:
            _,singular,vectors=np.linalg.svd(surface-surface.mean(axis=0),full_matrices=False)
            if singular[1]>1e-5:
                fitted=vectors[-1]
                if fitted[2]<0:fitted=-fitted
                if fitted[2]>.85:normal=fitted;plane_confidence=1.
        if self.compensate_tilt and .90 < normal[2] < .998:
            # 夹持时拟合法向的 Z 分量曾降到约 0.94。此时继续用测得的顶面重算
            # 近侧面边界，避免切回水平估计时方块中心突然跳变。
            axis_x = np.array([1., 0., 0.]) - normal[0]*normal
            axis_x /= np.linalg.norm(axis_x)
            basis = np.column_stack((axis_x, np.cross(normal, axis_x), normal))
            aligned = points @ basis
            low, high = np.percentile(aligned[:, :2], [1, 99], axis=0)
            if np.all(high-low <= self.edge_m*1.5):
                near_positive = (camera @ basis)[:2] >= np.median(aligned[:, :2], axis=0)
                center_xy = np.where(near_positive, high-self.edge_m/2, low+self.edge_m/2)
                position = basis @ np.r_[center_xy, np.percentile(aligned[:, 2], 90)-self.edge_m/2]
        confidence=float(min(1.,len(points)/40)*(.7+.3*plane_confidence))
        return CubeMeasurement(position,normal,confidence,len(points),centroid,frame.timestamp)


class UprightCubeDetector(OrangeCubeDetector):
    """由基座系顶面估计正立方块，支持桌面内旋转和斜视。"""

    def detect(self, frame, *, top_z_bounds_m=None):
        import cv2

        component = self._component(frame)
        if component is None:
            return None
        v, u, centroid = component
        depth = frame.depth_m[v, u]
        valid = np.isfinite(depth) & (depth > .02) & (depth < 3.)
        if valid.sum() < self.minimum_pixels:
            return None
        # 排除轮廓处误对齐的远处深度，再在基座 Z 轴寻找水平面的稠密支持。
        median = np.median(depth[valid])
        valid &= abs(depth - median) < 2 * self.edge_m
        points = backproject(frame, np.c_[u[valid], v[valid]])
        min_support = max(self.minimum_pixels, .17 * len(points))
        if top_z_bounds_m is not None:
            low, high = top_z_bounds_m
            points = points[(points[:, 2] >= low) & (points[:, 2] <= high)]
        if len(points) < self.minimum_pixels:
            return None
        band = max(.0015, .08 * self.edge_m)
        heights = np.sort(points[:, 2])
        end = np.searchsorted(heights, heights + 2 * band, side='right')
        counts = end - np.arange(len(heights))
        strong = np.flatnonzero(counts >= max(min_support, .75 * np.max(counts)))
        if not len(strong):
            return None
        # 选高处有充分支持的薄层，减少把侧面下部误作水平顶面的情况。
        above = heights[strong[-1]]
        top = points[(points[:, 2] >= above) & (points[:, 2] <= above + 2 * band)]
        xy, sides, angle_deg = cv2.minAreaRect(top[:, :2].astype(np.float32))
        # 斜视或遮挡导致有效顶面太窄时保留 HSV Mask，不输出未经几何约束的位置。
        if min(sides) < .55 * self.edge_m or max(sides) > 1.30 * self.edge_m:
            return None
        center = np.r_[xy, np.median(top[:, 2]) - self.edge_m / 2]
        confidence = min(1., len(top) / 40) * min(1., min(sides) / (0.85 * self.edge_m))
        return CubeMeasurement(center, np.array([0., 0., 1.]), float(confidence), len(top),
                               centroid, frame.timestamp, float(np.deg2rad(angle_deg)))


class VisualTracker:
    """用 detector 更新基座系位置和差分速度，timeout（秒）限制估计的新鲜度。

    update 接收单帧，state 按当前时间输出估计、可见性和失效标记。reset 清空回合历史。
    """
    def __init__(self,detector,*,timeout=.25):
        self.detector=detector;self.timeout=timeout;self.reset()

    def reset(self):
        self.measurement=None;self.velocity=np.zeros(3);self.last_capture=None;self.visible=False

    def update(self,frame):
        """检测新帧，以连续有效观测的时间差计算速度并平滑。"""
        found=self.detector.detect(frame);self.last_capture=frame.timestamp;self.visible=found is not None
        if found is not None:
            if self.measurement is not None:
                dt=found.timestamp-self.measurement.timestamp
                if dt<=0:raise ValueError('Camera timestamps must increase')
                raw=(found.position_m-self.measurement.position_m)/dt
                self.velocity=.25*raw+.75*self.velocity
            self.measurement=found
        return found

    def state(self,now):
        """返回当前基座系目标估计，尚未捕获目标时抛出 ValueError。"""
        if self.measurement is None:raise ValueError('Vision target not detected at observation pose')
        m=self.measurement;age=max(0.,float(now-m.timestamp))
        # Stale state is flagged. It is not attached to the TCP or replaced by
        # a simulator pose. The environment stops after the bounded timeout.
        return dict(position_m=m.position_m.copy(),velocity_m_s=self.velocity.copy(),normal=m.normal.copy(),
                    confidence=m.confidence if self.visible else 0.,visible=self.visible,age=age,
                    expired=age>self.timeout,pixels=m.pixels,centroid_px=m.centroid_px)
