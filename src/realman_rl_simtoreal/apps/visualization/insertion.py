"""渲染确定性物理回放。左图为夹爪近景，右图为整机和同一时刻的测量值。"""
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw, ImageFont

from ...tasks.insertion.env import InsertionEnv
from ...evaluation.insertion import actual_gap, rollout
from ...rl.algorithms.ppo_insertion import load
from ...tasks.insertion.config import InsertionConfig
from ...common.artifacts import write_json


def camera(lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


def render(args):
    if args.model:
        model, saved = load(args.model)
        config = InsertionConfig(**saved['environment'])
    else:
        model, config = None, InsertionConfig(uncertainty=4, observation_mode=args.observation_mode or 'initial_only')
    env = InsertionEnv(level=args.level, config=config)
    close = camera([.35, 0., .801], .2, 78, -19)
    wide = camera([.185, 0., 1.04], 1.10, 125, -22)
    font = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    title, body, small = [ImageFont.truetype(str(font), n) if font.exists()
                          else ImageFont.load_default(size=n) for n in (22, 17, 15)]
    frames = []
    background, white, muted, mint = '#101923', '#f3f6fa', '#abc1d2', '#67dfbf'
    scene = env.robot.model
    scene.vis.global_.offwidth = 640
    scene.vis.global_.offheight = 480
    scene.vis.quality.offsamples = 4
    with mujoco.Renderer(scene, 460, 624) as main, mujoco.Renderer(scene, 236, 312) as side:
        def tick(e, info):
            if e.steps % 2 and not e.done:
                return
            frame = Image.new('RGB', (960, 540), background)
            for renderer, view, xy in ((main, close, (8, 62)), (side, wide, (640, 62))):
                renderer.update_scene(e.robot.data, camera=view)
                frame.paste(Image.fromarray(renderer.render()), xy)
            draw = ImageDraw.Draw(frame)
            mode = 'Temporal PPO' if model else 'Contact guide'
            level = f'S{e.level}' + (f'  D{e.difficulty}' if e.difficulty is not None else '')
            draw.text((20, 16), f'RML63II-6FB    /    {mode}', font=title, fill=white)
            draw.text((932, 30), f'{level}     SEED  {args.seed}      {e.steps*e.config.control_period:.2f} s',
                      anchor='rm', font=body, fill=muted)
            status = ('HOLD' if e.held else 'CONTACT' if info and info['pushed']
                      else 'INSERT' if e.sensors.tip[2] < .04 else 'ALIGN')
            if not e.history.guide.opened:
                guide = e.history.guide
                if guide.retract:
                    status = 'UNLOAD'
                elif guide.push:
                    status = 'PUSH RIGHT' if guide.direction > 0 else 'PUSH LEFT'
            if e.done:
                status = info['termination_reason'].replace('_', ' ').upper()
            color = '#ff9d72' if e.done and not info['is_success'] else mint
            draw.text((660, 310), status, font=title, fill=color)
            if info:
                # 显示本周期最小余量，亚毫米越界也可从回放中直接读出。
                margin = info['margin_m']*1000
                draw.rounded_rectangle((20, 76, 240, 110), radius=6, fill=background)
                draw.text((32, 92), f'Edge margin   {margin:+.3f} mm', anchor='lm',
                          font=small, fill='#ff9d72' if margin < 0 else white)
                draw.rounded_rectangle((20, 118, 240, 178), radius=6, fill=background)
                draw.text((32, 135), 'PPO correction' if model else 'Guide only', font=small, anchor='lm', fill=muted)
                value = f'{info["residual_mm"]:.3f} mm   {info["residual_deg"]:.3f}°'
                draw.text((32, 159), value, font=small, anchor='lm', fill=white)
            frame.paste(Image.fromarray(e.robot.camera.frame.rgb).resize((176, 132)), (20, 346))
            draw.rectangle((20, 478, 195, 507), fill=background)
            label = 'Initial RGB-D' if config.observation_mode == 'initial_only' else 'Last wrist frame'
            draw.text((108, 493), label, font=small, anchor='mm', fill=mint)
            rows = [('Gap est. / true', f'{1000*e.sensors.gap:.2f} / {1000*actual_gap(e):.2f} mm'),
                    ('Insertion depth', f'{max(0., 1000*info["depth_m"]) if info else 0.:.2f} mm'),
                    ('Wrist load', f'{info["force_n"] if info else 0.:.2f} N'),
                    ('Stable hold', f'{e.held*e.robot.dt:.2f} s')]
            for i, (label, value) in enumerate(rows):
                y = 367+i*34
                draw.text((660, y), label, font=small, fill=muted, anchor='lm')
                draw.text((930, y), value, font=body, fill=white, anchor='rm')
            draw.rectangle((660, 506, 930, 510), fill='#374756')
            if e.held:
                draw.rectangle((660, 506, 660+int(270*min(1., e.held/e.hold_ticks)), 510), fill=mint)
            frames.append(frame)

        result = rollout(env, model, args.seed, tick)
    env.close()
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    # 20 Hz 中每隔一步取一帧，末帧停留以便核对结果。
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0,
                   duration=[100]*(len(frames)-1)+[1100], optimize=False)
    frames[-1].save(out.with_suffix('.png'))
    write_json(out.with_suffix('.json'), result)
    print(result)
