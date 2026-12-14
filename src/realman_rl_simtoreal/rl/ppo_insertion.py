"""兼容旧训练与评估脚本，实现在 rl.algorithms.ppo_insertion。"""
from .algorithms.ppo_insertion import (
    contract as contract,
    load as load,
    make_model as make_model,
)
