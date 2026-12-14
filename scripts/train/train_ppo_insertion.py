"""从稳定夹持状态训练六自由度残差 PPO。"""
import argparse
from pathlib import Path

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--uncertainty', type=int, choices=range(5),
                        help='固定 S5，逐级增加至指定的不确定性等级。省略沿用原几何课程')
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--n-steps', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--timesteps', type=int, default=49152)
    args = parser.parse_args()
    if (min(args.n_envs, args.timesteps) < 1 or min(args.n_steps, args.batch_size) < 2
            or args.seed < 0 or args.n_envs*args.n_steps % args.batch_size):
        parser.error('Use positive counts, a nonnegative seed and complete minibatches')
    from realman_rl_simtoreal.apps.training.insertion import train
    train(args)
