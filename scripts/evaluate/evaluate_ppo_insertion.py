"""从物理预夹持开始独立回放一组插入任务。"""
import argparse
from pathlib import Path
from multiprocessing import Pool


def evaluate(args, seeds):
    from realman_rl_simtoreal.evaluation.insertion import evaluate_batch
    from realman_rl_simtoreal.tasks.insertion.config import InsertionConfig
    if args.base:
        model, config = None, InsertionConfig(uncertainty=args.uncertainty,
                                              observation_mode=args.observation_mode or 'initial_only')
    else:
        from realman_rl_simtoreal.rl.algorithms.ppo_insertion import load
        model, saved = load(args.model)
        config = InsertionConfig(**saved['environment'])
    return evaluate_batch(model, config, args.level, seeds, trace=args.trace)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--model', type=Path)
    mode.add_argument('--base', action='store_true', help='同接口零残差规控诊断')
    parser.add_argument('--uncertainty', type=int, choices=range(5), help='仅用于 --base，缺省为 4')
    parser.add_argument('--observation-mode', choices=('initial_only', 'wrist_hsv'), help='仅用于 --base')
    parser.add_argument('--trace', action='store_true', help='保存逐周期指令、传感器、估计与物理核验')
    parser.add_argument('--seeds', type=int, nargs='+', help='按指定场景复测，代替连续种子')
    parser.add_argument('--level', type=int, choices=range(6), default=5)
    parser.add_argument('--seed-start', type=int, default=90000)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    if min(args.episodes, args.workers) < 1 or args.seed_start < 0:
        parser.error('Invalid episode count, workers or seed')
    from realman_rl_simtoreal.evaluation.insertion import summarize
    from realman_rl_simtoreal.common.artifacts import write_json, file_sha256
    if args.base and args.uncertainty is None:
        args.uncertainty = 4
    if args.model and (args.uncertainty is not None or args.observation_mode):
        parser.error('Model evaluation uses the saved environment')
    seeds = args.seeds or list(range(args.seed_start, args.seed_start+args.episodes))
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error('Choose distinct nonnegative seeds')
    batch = (len(seeds)+args.workers-1)//args.workers
    jobs = [(args, seeds[i:i+batch]) for i in range(0, len(seeds), batch)]
    if len(jobs) > 1:
        with Pool(len(jobs)) as pool:
            episodes = [r for chunk in pool.starmap(evaluate, jobs) for r in chunk]
    else:
        episodes = evaluate(*jobs[0])
    result = dict(model=str(args.model) if args.model else 'base', level=args.level,
                  sha256=file_sha256(args.model) if args.model else None, difficulty=episodes[0]['difficulty'],
                  summary=summarize(episodes), episodes=episodes)
    write_json(args.json, result)
    print(result['summary'])
