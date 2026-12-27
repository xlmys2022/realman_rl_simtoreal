"""Reach + Lift 真机部署，或使用 insertion 子命令执行预夹持传统插入。"""

import argparse
import sys
from pathlib import Path

from realman_rl_simtoreal.deployment import (
    DEFAULT_PPO_CHECKPOINT,
    DEFAULT_PPO_RUN_DIR,
    DEFAULT_REACH_CHECKPOINT,
    LIVE_CONTROL_PERIOD_MS,
    RunLog,
    insertion_command,
    print_json,
    run_insertion,
    run_ppo,
)
from realman_rl_simtoreal.hardware.arm import add_arm_arguments
from realman_rl_simtoreal.preflight import DEFAULT_PROFILE, read_deployment_profile, read_site
from realman_rl_simtoreal.vision import load_calibration


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['insertion']:
        parser = argparse.ArgumentParser(prog='deploy.py insertion', description='预夹持插入，默认只读视觉与路径预检')
        parser.add_argument('--force-report', type=Path, help='通过测力测试的 summary.json')
        parser.add_argument('--camera-timeout-ms', type=int, default=2000)
        return insertion_command(parser, argv[1:], run_insertion)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lift-model", dest="model", type=Path, default=DEFAULT_PPO_CHECKPOINT)
    parser.add_argument("--reach-model", type=Path, default=DEFAULT_REACH_CHECKPOINT)
    parser.add_argument(
        "--control-period-ms",
        type=int,
        default=LIVE_CONTROL_PERIOD_MS,
        help="真机 SDK 采样和下发周期，50–100 ms，默认 100 ms",
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_PPO_RUN_DIR, help="每次运行的共享日志目录")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="现场标定及工位限值清单")
    preparation = parser.add_mutually_exclusive_group()
    preparation.add_argument("--prepare-site", type=Path, help="可选的启动工作空间约束，单独使用时只到观察位")
    preparation.add_argument("--from-zero", action="store_true", help="显式核对当前为六轴零位")
    preparation.add_argument("--resume-zero", action="store_true", help="从已预检的零位关节路径停点继续到观察位")
    parser.add_argument("--validate-site", action="store_true", help="仅校验文件，离线退出")
    parser.add_argument("--plan-observation", action="store_true", help="读取当前真机位姿并生成到观察位的关节路径")
    parser.add_argument("--release-at-table", action="store_true", help="确认后先在台面夹持高度原位张开，再回观察位")
    parser.add_argument("--execute", action="store_true", help="由现场操作员在终端确认后执行一个回合")

    parser.add_argument("--camera-timeout-ms", type=int, default=2000)
    add_arm_arguments(parser, required=False)
    args = parser.parse_args(argv)
    if not 50 <= args.control_period_ms <= 100:
        parser.error("PPO --control-period-ms 必须在 50–100 内")
    if args.release_at_table and (not args.execute or args.plan_observation or args.from_zero or args.resume_zero):
        parser.error("--release-at-table 需要 --execute 从台面夹持停点启动")
    prepare = args.prepare_site is not None or args.from_zero or args.resume_zero
    if args.plan_observation and (args.execute or args.validate_site):
        parser.error("PPO --plan-observation 是独立的真机只读检查")
    if (args.from_zero or args.resume_zero) and not (args.execute or args.validate_site or args.plan_observation):
        parser.error("PPO 零位路径需要 --execute、--plan-observation 或 --validate-site")
    if prepare and not (args.validate_site or args.plan_observation or sys.stdin.isatty()):
        parser.error("PPO 现场准备动作需要交互终端")
    if args.execute and (args.validate_site or not sys.stdin.isatty()):
        parser.error("--execute 需要现场交互终端，且不能与 --validate-site 同时使用")
    if not args.validate_site and not args.ip:
        parser.error("真机只读检查或动作验收需要 --ip")

    log = None
    try:
        if not args.validate_site:
            log = RunLog(args.run_dir)
            log.stage('configuration')
            print_json({"ppo_run_summary": str(log.summary_path)})
        profile = read_deployment_profile(args.profile)
        return run_ppo(
            args, load_calibration(profile.calibration), read_site(profile.grasp_site), log, profile=profile
        )
    except (KeyboardInterrupt, EOFError):
        if log is not None:
            log.finish('interrupted')
        return 130
    except (RuntimeError, OSError, ValueError) as exc:
        if log is not None:
            log.finish('failed', error=str(exc), error_type=type(exc).__name__)
        print(f"本次验收中止 · {exc}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
