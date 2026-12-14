#!/usr/bin/env python3
"""只读测量 20 Hz 臂爪反馈覆盖率、查询时延与配对时序。"""

import argparse
from pathlib import Path
import sys

from realman_rl_simtoreal.apps.cli.real_hardware import add_arm_arguments, print_json
from realman_rl_simtoreal.common.monitoring.communication import collect_communication_telemetry
from realman_rl_simtoreal.hardware.gripper import RealManGripper
from realman_rl_simtoreal.hardware.realman import RealManArm
from realman_rl_simtoreal.common.artifacts import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arm_arguments(parser, required=True)
    parser.add_argument("--cycles", type=int, default=120, help="待采样周期数，每周期 50 ms")
    parser.add_argument("--json", type=Path, help="将完整采样写入新 JSON 文件")
    args = parser.parse_args(argv)
    if args.cycles < 1:
        parser.error("--cycles 必须为正整数")
    if args.json is not None and args.json.exists():
        parser.error("--json 必须指定尚不存在的文件")
    try:
        with RealManArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms) as arm:
            report = collect_communication_telemetry(arm, RealManGripper(arm), cycles=args.cycles)
        if args.json is None:
            print_json(report)
        else:
            write_json(args.json, report, ensure_ascii=False)
            print_json(dict(json=str(args.json), **report["summary"]))
        return 0 if report["summary"]["read_only_check_passed"] else 1
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"臂爪通信检查失败 · {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
