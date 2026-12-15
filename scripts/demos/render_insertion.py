"""离屏生成插入任务回放 GIF、末帧和回合记录。"""
import argparse
from pathlib import Path

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--model', type=Path)
    mode.add_argument('--base', action='store_true', help='仅回放 D4 的传统规控')
    parser.add_argument('--observation-mode', choices=('initial_only', 'wrist_hsv'), help='仅用于 --base')
    parser.add_argument('--level', type=int, choices=range(6), default=5)
    parser.add_argument('--seed', type=int, default=90000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.model and args.observation_mode:
        parser.error('Model playback uses the saved observation mode')
    if args.output.suffix.lower() != '.gif':
        parser.error('Choose a GIF output')
    from realman_rl_simtoreal.apps.visualization.insertion import render
    render(args)
