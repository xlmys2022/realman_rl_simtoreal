"""保留 SB3 检查点中的策略导入路径，实现在 rl.policies。"""
from .policies.joint import (
    CorrelatedPositionNoise as CorrelatedPositionNoise,
    SmoothJointPolicy as SmoothJointPolicy,
)
