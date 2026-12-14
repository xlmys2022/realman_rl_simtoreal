"""全程使用世界坐标系、米、弧度和秒。"""
from dataclasses import dataclass

CENTER = (.35, 0.)
TABLE = .75
AREA_HALF = (.060, .025)
BLOCK = (.04, .04, .04)
PEG = (.02, .04, .07)
DENSITY = 1040.
SPACING = .065
TIP_OFFSET = .044  # TCP 到插入块底面中心，沿工具 +Z
START_HEIGHT = .050
DOWN = ((1., 0., 0.), (0., -1., 0.), (0., 0., -1.))


@dataclass(frozen=True)
class InsertionConfig:
    physics_timestep: float = .001
    control_period: float = .05
    tcp_request_speed_limit_m_s: float = .047
    joint_step: float = .00872
    cartesian_smoothing: float = 1.
    max_reference_lag: float = .005
    max_rotation_lag: float = .045
    workspace_low: tuple = (.305, -.04, TABLE + TIP_OFFSET)
    workspace_high: tuple = (.395, .04, TABLE + .135)
    hold_seconds: float = .5
    max_steps: int = 160
    uncertainty: int | None = None  # None 保留 v1，0～4 使用新观测与控制。

    def __post_init__(self):
        if self.uncertainty is not None:
            if self.uncertainty not in range(5):
                raise ValueError('Unknown uncertainty level')
            # 给偏短的夹持长度留行程，实际台面接触仍由物理监督。
            if self.workspace_low[2] == TABLE+TIP_OFFSET:
                object.__setattr__(self, 'workspace_low', (*self.workspace_low[:2], TABLE+TIP_OFFSET-.0015))
        if self.max_steps < 1 or not self.hold_seconds >= self.physics_timestep > 0:
            raise ValueError('Invalid insertion duration')
