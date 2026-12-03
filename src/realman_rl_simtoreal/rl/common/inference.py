"""共用的 PPO 确定性推理。返回未经 Box 裁剪的网络动作。"""


def load_cpu_ppo(path, *, threads=1):
    """在 CPU 上加载 SB3 权重，任务侧继续校验各自的观察及控制契约。"""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(threads)
    return PPO.load(path, device='cpu')


def deterministic_action(model, observation):
    import torch

    policy = model.policy
    tensor, _ = policy.obs_to_tensor(observation)
    with torch.no_grad():
        action = policy.get_distribution(tensor).get_actions(deterministic=True)
    return action.cpu().numpy().reshape(model.action_space.shape)
