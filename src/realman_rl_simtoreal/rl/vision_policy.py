"""保留 SB3 检查点中的策略导入路径，实现在 rl.policies。"""
from .policies.vision import (
    VisualCartesianGoalFeatures as VisualCartesianGoalFeatures,
    VisualReachGraspNetworks as VisualReachGraspNetworks,
    VisualReachGraspPPOPolicy as VisualReachGraspPPOPolicy,
    transfer_visual_observation_inputs as transfer_visual_observation_inputs,
)
from .policies.geometric import (
    visual_grasp_prior as visual_grasp_prior,
    GeometricVisualGraspNetworks as GeometricVisualGraspNetworks,
    GeometricVisualGraspPPOPolicy as GeometricVisualGraspPPOPolicy,
)
