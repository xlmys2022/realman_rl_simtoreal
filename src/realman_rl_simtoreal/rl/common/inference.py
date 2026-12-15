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


def action_mean_jacobian(model, observation):
    """单个观测下高斯策略均值对输入的局部导数，不写入网络参数的梯度。"""
    import torch

    x = torch.as_tensor(observation[None], device=model.device).requires_grad_()
    mean = model.policy.get_distribution(x).distribution.mean[0]
    rows = [torch.autograd.grad(y, x, retain_graph=True)[0][0] for y in mean]
    return torch.stack(rows).detach().cpu().numpy()
