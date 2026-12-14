"""兼容旧训练与评估脚本，实现在 rl.algorithms.ppo_reach。"""
from .algorithms.ppo_reach import (
    PPO_CONFIG as PPO_CONFIG,
    TRAIN_METRICS as TRAIN_METRICS,
    PPOAudit as PPOAudit,
    make_ppo as make_ppo,
    crossed_thresholds as crossed_thresholds,
    post_update_metrics as post_update_metrics,
    save_ppo_checkpoint as save_ppo_checkpoint,
    load_ppo as load_ppo,
    parameter_hashes as parameter_hashes,
    optimizer_steps as optimizer_steps,
)
