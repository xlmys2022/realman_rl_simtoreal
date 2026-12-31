"""固定种子评估和可选的 MuJoCo 回放。Insertion --base 将残差置零。"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import monotonic, sleep

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from realman_rl_simtoreal import MODELS, settings
from realman_rl_simtoreal.insertion import INSERTION_VERSION
from realman_rl_simtoreal.policy import load_model, make_env

METRICS = {
    'reach': ('goals_completed', 'distance_m'),
    'lift': ('clearance_m', 'hold_seconds', 'max_clearance_m'),
    'insertion': ('depth_mm', 'margin_mm', 'force_n', 'hold_s'),
}


def camera(point, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = point
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


class Replay:
    """显示和 GIF 共享同一帧。显示时不额外采集策略相机，也不改变物理状态。"""

    def __init__(self, stack, env, args):
        self.task = args.task
        self.robot = getattr(env, 'robot', env)
        self.view = {
            'reach': camera([0, 0, 1.06], 1.35, 125, -21),
            'lift': camera([0.334, 0, 0.84], 0.37, 123, -20),
            'insertion': camera([0.35, 0, 0.801], 0.2, 78, -19),
        }[self.task]
        self.renderer = stack.enter_context(mujoco.Renderer(self.robot.model, 360, 480))
        self.font = ImageFont.load_default(size=15)
        self.frames = []
        self.gif = args.gif
        self.window = None
        if args.render:
            import tkinter as tk

            self.window = tk.Tk()
            self.window.title('RealMan • ' + args.task)
            self.panel = tk.Label(self.window)
            self.panel.pack()
            self.window.protocol('WM_DELETE_WINDOW', self.stop)
            self.window.bind('<Escape>', self.stop)
            stack.callback(self.window.destroy)
        self.last = -1
        self.time = monotonic()

    def stop(self, *_):
        raise SystemExit(0)

    def draw(self, seed, step, info, goal=None):
        r = self.robot
        if r.data.time - self.last < 0.09999 and not info.get('termination_reason'):
            return
        self.last = r.data.time
        self.renderer.update_scene(r.data, camera=self.view)
        if goal is not None:
            scene = self.renderer.scene
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.full(3, 0.009),
                goal,
                np.eye(3).ravel(),
                np.array([0.08, 0.95, 0.55, 0.85], np.float32),
            )
            scene.ngeom += 1
        frame = Image.new('RGB', (720, 404), '#111d29')
        frame.paste(Image.fromarray(self.renderer.render()), (0, 44))
        if self.task != 'reach':
            self.renderer.update_scene(r.data, camera=camera([0.19, 0, 1.04], 1.10, 125, -22))
            frame.paste(Image.fromarray(self.renderer.render()).resize((240, 180)), (480, 44))
        draw = ImageDraw.Draw(frame)
        draw.text(
            (14, 14),
            f'RML63II-6FB    /    {self.task.upper()}      seed {seed}   step {step}   {r.data.time:.2f}s',
            font=self.font,
            fill='white',
        )
        status = info.get('termination_reason') or 'running'
        draw.text((495, 240), status, font=self.font, fill='#78dfbd')
        for i, key in enumerate(METRICS[self.task]):
            if key in info:
                draw.text((495, 275 + 26 * i), f'{key}  {info[key]:.4g}', font=self.font, fill='#e7eff9')
        if self.window:
            from PIL import ImageTk

            self.panel.image = ImageTk.PhotoImage(frame)
            self.panel.configure(image=self.panel.image)
            self.window.update()
            sleep(max(0, 0.1 - (monotonic() - self.time)))
            self.time = monotonic()
        if self.gif:
            self.frames.append(frame.convert('P', palette=Image.Palette.ADAPTIVE))


def episode(env, model, seed, task, view, trace):
    if view:
        view.last = -1
        if task == 'lift':
            env.startup_tick = lambda robot, stage: view.draw(seed, 0, dict(termination_reason='', stage=stage))
    obs, _ = env.reset(seed=seed)
    steps, total = 0, 0.0
    peak_force = 0.0
    while True:
        goal = obs['desired_goal'].copy() if task == 'reach' else None
        action = (
            np.zeros(env.action_space.shape, np.float32)
            if model is None
            else model.predict(obs, deterministic=True)[0]
        )
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        steps += 1
        metrics = {key: float(info[key]) for key in METRICS[task]}
        peak_force = max(peak_force, info.get('force_n', 0.0))
        if view:
            view.draw(seed, steps, info, goal)
        if trace:
            trace.write(
                json.dumps(
                    dict(
                        seed=seed,
                        step=steps,
                        action=action.tolist(),
                        reward=float(reward),
                        reason=info['termination_reason'],
                        **metrics,
                    ),
                    allow_nan=False,
                )
                + '\n'
            )
        if terminated or truncated:
            break
    success = bool(info['is_success'])
    if task == 'insertion':
        r = env.robot
        metrics.update(peak_force_n=peak_force, gripped=bool(min(r.policy.grip(r.model, r.data)) > 0.1))
        if success and not (metrics['gripped'] and env.held >= env.hold_ticks):
            raise RuntimeError('插入终态与物理验收不一致')
    if task == 'lift' and success and not info['physical_audit_success']:
        raise RuntimeError('缺少实际稳定夹持')
    return dict(seed=seed, steps=steps, success=success, reason=info['termination_reason'], reward=total, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=list(METRICS))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--base', action='store_true')
    parser.add_argument('--level', type=int, choices=range(6))
    parser.add_argument('--uncertainty', type=int, choices=range(5))
    parser.add_argument('--observation-mode', choices=['initial_only', 'wrist_hsv'])
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--gif', type=Path)
    parser.add_argument('--json', type=Path)
    parser.add_argument('--trace', type=Path, help='按步输出动作、回报与任务指标 JSONL')
    args = parser.parse_args()
    task = args.task
    if task != 'insertion' and (args.base or args.level is not None or args.uncertainty is not None):
        parser.error('仅 Insertion 使用 --base、--level 和 --uncertainty')
    if (args.observation_mode and not args.base) or (args.model and args.base):
        parser.error('--base 可指定观测模式，PPO 使用模型的观测模式')
    if args.seeds and (args.seed is not None or args.episodes != 1):
        parser.error('请使用 --seeds 或 --seed 与 --episodes')
    seed = args.seed if args.seed is not None else {'reach': 191000, 'lift': 707600, 'insertion': 108}[task]
    seeds = args.seeds or range(seed, seed + args.episodes)
    if not seeds or min(seeds) < 0 or (args.gif and len(seeds) > 1):
        parser.error('种子须非负，至少一个回合，GIF 仅支持单回合')
    if args.base:
        model, cfg = None, settings(task)
        if args.observation_mode:
            cfg['environment']['observation_mode'] = args.observation_mode
    else:
        model, cfg = load_model(args.model or MODELS / task / 'model.zip', task)
    if args.uncertainty is not None:
        cfg['environment']['uncertainty'] = args.uncertainty
    for path in (args.json, args.gif, args.trace):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                parser.error(f'文件已存在 {path}')
    with ExitStack() as stack:
        env = make_env(task, cfg['environment'], level=5 if args.level is None else args.level)
        stack.callback(env.close)
        trace = stack.enter_context(args.trace.open('x')) if args.trace else None
        view = Replay(stack, env, args) if args.render or args.gif else None
        rows = []
        for seed in seeds:
            row = episode(env, model, seed, task, view, trace)
            print(json.dumps(row), flush=True)
            rows.append(row)
        if args.gif:
            view.frames[0].save(args.gif, save_all=True, append_images=view.frames[1:], duration=100, loop=0)
    result = dict(
        task=task,
        base=args.base,
        success_rate=float(np.mean([x['success'] for x in rows])),
        mean_reward=float(np.mean([x['reward'] for x in rows])),
    )
    if task == 'insertion':
        result['evaluation_version'] = INSERTION_VERSION
    print(json.dumps(result))
    if args.json:
        with args.json.open('x') as f:
            json.dump(dict(result, episodes=rows), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
