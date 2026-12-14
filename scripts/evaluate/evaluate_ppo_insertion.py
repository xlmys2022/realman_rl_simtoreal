"""从物理预夹持开始独立回放一组插入任务。"""
import argparse
from pathlib import Path
from multiprocessing import Pool


def evaluate(args, start, stop):
    from realman_rl_simtoreal.evaluation.insertion import evaluate_batch
    from realman_rl_simtoreal.rl.algorithms.ppo_insertion import load
    from realman_rl_simtoreal.tasks.insertion.config import InsertionConfig
    model, saved = load(args.model)
    return evaluate_batch(model, InsertionConfig(**saved['environment']), args.level, range(start, stop))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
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
    stop = args.seed_start+args.episodes
    batch = (args.episodes+args.workers-1)//args.workers
    jobs = [(args, i, min(i+batch, stop)) for i in range(args.seed_start, stop, batch)]
    if len(jobs) > 1:
        with Pool(len(jobs)) as pool:
            episodes = [r for chunk in pool.starmap(evaluate, jobs) for r in chunk]
    else:
        episodes = evaluate(*jobs[0])
    result = dict(model=str(args.model), sha256=file_sha256(args.model), level=args.level,
                  summary=summarize(episodes), episodes=episodes)
    write_json(args.json, result)
    print(result['summary'])
