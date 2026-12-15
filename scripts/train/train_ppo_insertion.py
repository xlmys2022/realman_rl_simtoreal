"""从腕部观察位训练时序插入 PPO。"""
import argparse
from pathlib import Path

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--init-model', type=Path, help='加载同接口 PPO 与优化器，在目标难度追加训练')
    parser.add_argument('--uncertainty', type=int, choices=range(5),
                        help='固定 S5，逐级增加至指定的不确定性等级。省略沿用原几何课程')
    parser.add_argument('--observation-mode', choices=('initial_only', 'wrist_hsv'), default='initial_only')
    parser.add_argument('--history-steps', type=int, default=16)
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--n-steps', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--timesteps', type=int, default=49152)
    args = parser.parse_args()
    if args.history_steps < 4:
        parser.error('Temporal insertion requires at least four history steps')
    if (min(args.n_envs, args.timesteps) < 1 or min(args.n_steps, args.batch_size) < 2
            or args.seed < 0 or args.n_envs*args.n_steps % args.batch_size):
        parser.error('Use positive counts, a nonnegative seed and complete minibatches')
    from realman_rl_simtoreal.apps.training.insertion import train
    train(args)
