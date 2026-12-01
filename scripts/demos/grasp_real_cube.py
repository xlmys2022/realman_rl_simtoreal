#!/usr/bin/env python3
"""RealMan 直线、夹爪、传统视觉抓取与纯 PPO 抓取。默认只读。"""

import argparse
from dataclasses import asdict
from math import isfinite
from pathlib import Path
import sys

from realman_rl_simtoreal.apps.cli.real_hardware import add_arm_arguments, print_json
from realman_rl_simtoreal.deployment.calibration import DEFAULT_CALIBRATION, load_calibration
from realman_rl_simtoreal.deployment.grasp_config import grasp_site, gripper_opening_limits, motion_limits, read_site
from realman_rl_simtoreal.deployment.gripper_calibration import load_gripper_calibration
from realman_rl_simtoreal.deployment.ppo_grasp import (
    LIVE_CYCLE_TOLERANCE_S, LIVE_MAX_SKIPPED_CYCLES, RealManPPOTransport, combined_ppo_site, execute_ppo_grasp,
    ppo_zero_approach, prepare_ppo_start,
)
from realman_rl_simtoreal.deployment.ppo_preflight import collect_ppo_preflight, validate_ppo_site
from realman_rl_simtoreal.deployment.ppo_shadow import DEFAULT_PPO_CHECKPOINT, RealPPOShadow
from realman_rl_simtoreal.deployment.real_grasp import (
    GRASP_STAGES, check_tcp_path, execute_grasp, inspect_grasp_observation, plan_grasp, requested_grasp_stages,
)
from realman_rl_simtoreal.deployment.vision import RealCubeLocalizer
from realman_rl_simtoreal.hardware.realman import RealManArm, RealManGripper
from realman_rl_simtoreal.hardware.realman_config import REALMAN_TABLETOP
from realman_rl_simtoreal.hardware.realsense import RealSenseCamera
from realman_rl_simtoreal.tasks.grasp.tabletop_policy_io import JAW_WIDTH_SCALE_M


def confirm_motion(action, details):
    """每个 SDK 动作单独显示参数，经现场交互终端输入同名阶段才可发出。"""
    if not sys.stdin.isatty():
        return False
    print_json({"request_confirmation": action, **details})
    token = action.upper()
    return input(f"现场确认区域安全并核对动作参数后输入 {token}，回车取消 > ").strip() == token


def warm_up_vision(camera):
    # 近桌时开流颜色收敛更慢。先丢弃约四秒的配对帧，再用原有门限定位。
    for _ in range(4 * camera.info["color_fps"]):
        camera.capture()


def survey(args, calibration, data):
    """现场限值未填完整时仍可只读核验方块与观察姿态。"""
    geometry = data.get("grasp")
    table = geometry.get("table_z_base_m") if isinstance(geometry, dict) else None
    if type(table) not in (int, float) or not isfinite(table):
        raise ValueError("实测 grasp.table_z_base_m 未填写")
    if not isfinite(args.max_spread_mm) or args.max_spread_mm <= 0:
        raise ValueError("--max-spread-mm 须为有限正数")
    with RealManArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms) as arm:
        state = arm.read_state()
        print_json({"controller": arm.identity, "frames": arm.read_frames(),
                    "collision_stage": arm.read_collision_stage(), "joint_deg": state.joint_deg.tolist(),
                    "controller_pose_m_rad": state.controller_pose_m_rad.tolist(),
                    "gripper": asdict(RealManGripper(arm).read_state())})
        with RealSenseCamera(serial=calibration.camera_serial, timeout_ms=args.camera_timeout_ms) as camera:
            warm_up_vision(camera)
            localizer = RealCubeLocalizer(calibration, outline_yaw=True)
            estimate = localizer.estimate_stationary(camera, arm, max_spread_m=args.max_spread_mm / 1000)
    print_json(dict(status="survey_complete", **inspect_grasp_observation(estimate, table, calibration.cube_edge_m)))
    return 0


def run_ppo(args, calibration, data):
    policy = RealPPOShadow(args.model, cycle_tolerance_s=LIVE_CYCLE_TOLERANCE_S if args.execute else 0.,
                           max_skipped_cycles=LIVE_MAX_SKIPPED_CYCLES if args.execute else 0)
    live_config = args.gripper_calibration is not None
    site = grasp_site(data, calibration, until="lift" if live_config else "open")
    regions = (site.motion,)
    if args.observation_site is not None:
        observation_site = grasp_site(read_site(args.observation_site), calibration, until="pregrasp")
        validate_ppo_site(policy, observation_site, calibration)
        regions = (observation_site.motion, site.motion)
        site = combined_ppo_site(site, observation_site)
    validate_ppo_site(policy, site, calibration)
    if live_config:
        if site.geometry.grasp_tcp_z_base_m + policy.config.lift_height > site.motion.workspace_max_m[2]:
            raise ValueError("现场工作空间上界未覆盖策略抬升高度")
        gaps = load_gripper_calibration(args.gripper_calibration)
        margin = policy.config.jaw_margin
        gaps.require_coverage(margin, JAW_WIDTH_SCALE_M - margin, require_commands=True)
    zero_approach = ppo_zero_approach(policy, site) if args.from_zero or args.resume_zero else None
    prepare_motion = zero_approach[0] if zero_approach is not None else None
    if args.prepare_site is not None:
        prepare_motion = motion_limits(read_site(args.prepare_site), calibration)
        prepare_motion.require_in_workspace(policy.start_tcp_base_m, "准备阶段的目标观察位")
    print_json({"command": "ppo", "site": str(args.site),
                "observation_site": str(args.observation_site) if args.observation_site else None,
                "prepare_site": str(args.prepare_site) if args.prepare_site else None,
                "prepare_from_zero": args.from_zero,
                "resume_from_zero_path": args.resume_zero,
                "calibration": str(calibration.path),
                "calibration_sha256": calibration.checksum(), "checkpoint_sha256": policy.checkpoint_sha256,
                "approved_site_stage": data.get("max_grasp_stage", "lift"),
                "scope": "ppo_execution_requested" if args.execute else
                         "prepare_requested" if prepare_motion is not None and not args.validate_site else "read_only",
                "motion_enabled": (args.execute or prepare_motion is not None) and not args.validate_site,
                "ready_for_live_motion": False})
    if args.validate_site:
        return 0
    if prepare_motion is not None:
        with RealManArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms, limits=prepare_motion,
                        enable_motion=True, confirm=confirm_motion) as arm:
            print_json(prepare_ppo_start(policy, site, prepare_motion, arm, gaps, zero_approach=zero_approach,
                                         resume_zero=args.resume_zero))
        if not args.execute:
            return 0
    config = policy.config
    with RealManArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms, limits=site.motion,
                    enable_motion=args.execute) as arm:
        with RealSenseCamera(serial=calibration.camera_serial, width=config.vision_width,
                             height=config.vision_height, fps=REALMAN_TABLETOP.camera_fps,
                             timeout_ms=args.camera_timeout_ms) as camera:
            if args.execute:
                transport = RealManPPOTransport(policy, site, arm, camera, gaps, warm_up=warm_up_vision,
                                                workspace_regions=regions)
                try:
                    report = execute_ppo_grasp(policy, transport, site.motion, confirm_motion)
                except (RuntimeError, OSError, ValueError):
                    if transport.motion_sent:
                        print_json({"status": "ppo_aborted_after_motion_request", "motion_sent": True,
                                    "feedback_slots_skipped": transport.skipped_feedback_cycles})
                    raise
                report["motion_sent"] = transport.motion_sent
                report["ppo_reach_arrival"] = transport.reach_arrival
                report["feedback_slots_skipped"] = transport.skipped_feedback_cycles
            else:
                gripper = RealManGripper(arm, limits=site.gripper)
                report = collect_ppo_preflight(policy, site, calibration, arm, gripper, camera,
                                               warm_up=warm_up_vision)
    print_json(report)
    if args.execute:
        if report["status"] == "hold_estimated_requires_independent_confirmation" and report["motion_sent"]:
            if input("独立确认方块底面离台至少 28 mm 并稳定保持 2 秒后输入 LIFT_CONFIRMED，回车结束 > ").strip() == "LIFT_CONFIRMED":
                print_json({"status": "physical_grasp_confirmed_by_operator", "physical_success": True})
                return 0
        return 2
    return 0 if report["observation_pose_accepted"] and report["final_frame_accepted"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    move = commands.add_parser("move", help="核对单条固定姿态的基座系 TCP 直线")
    target = move.add_mutually_exclusive_group(required=True)
    target.add_argument("--tcp", nargs=3, type=float, metavar=("X", "Y", "Z"))
    target.add_argument("--delta-base-mm", nargs=3, type=float, metavar=("DX", "DY", "DZ"),
                        help="从当前实测 TCP 出发的基座系增量，以毫米计")
    move.add_argument("--position-tolerance-mm", type=float, default=1.,
                      help="实测 TCP 到位容差，以毫米计，默认 1")
    move.add_argument("--speed-pct", type=int, required=True)
    open_jaw = commands.add_parser("open", help="验收夹爪低速张满及现场开口读回")
    grasp = commands.add_parser("grasp", help="定位后逐段验收传统抓取和抬升")
    grasp.add_argument("--until", choices=GRASP_STAGES, default="lift")
    grasp.add_argument("--from", dest="checkpoint", choices=("pregrasp", "descend", "close"),
                       help="从经现场核验的停稳检查点续行，保持当前 XY 与腕姿")
    survey_pose = commands.add_parser("survey", help="只读采集固定俯视观察位的可见性和偏差")
    survey_pose.set_defaults(execute=False, validate_site=False)
    survey_pose.add_argument("--max-spread-mm", type=float, default=3., help="只读采样的中心离散限值（mm）")
    ppo = commands.add_parser("ppo", help="预检或经操作员确认执行一次纯 PPO 抓取")
    ppo.add_argument("--model", type=Path, default=DEFAULT_PPO_CHECKPOINT)
    ppo.add_argument("--observation-site", type=Path, help="可与低位抓取配置一同使用的已验收观察位工作空间")
    preparation = ppo.add_mutually_exclusive_group()
    preparation.add_argument("--prepare-site", type=Path, help="由操作员确认的观察位准备范围，设置夹距并低速回观察位")
    preparation.add_argument("--from-zero", action="store_true", help="传统关节规划从六轴零位到观察位后交给 PPO")
    preparation.add_argument("--resume-zero", action="store_true", help="从已预检的零位关节路径停点继续到观察位")
    ppo.add_argument("--gripper-calibration", type=Path, help="现场实测的夹爪回读和位置指令标定 JSON")
    ppo.add_argument("--validate-site", action="store_true", help="仅校验文件，离线退出")
    ppo.add_argument("--execute", action="store_true", help="由现场操作员在终端确认后执行一个回合")
    for vision_command in (grasp, survey_pose, ppo):
        vision_command.add_argument("--camera-timeout-ms", type=int, default=2000)
    for command in (move, open_jaw, grasp, survey_pose, ppo):
        add_arm_arguments(command, required=command is survey_pose)
        command.add_argument("--site", type=Path, required=True, help="经现场验收的抓取 JSON")
        command.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    for command in (move, open_jaw, grasp):
        command.add_argument("--validate-site", action="store_true", help="仅校验文件，离线退出")
        command.add_argument("--execute", action="store_true", help="启用动作提示，仍须逐条人工确认")

    args = parser.parse_args(argv)
    if args.command == "ppo":
        prepare = args.prepare_site is not None or args.from_zero or args.resume_zero
        if (args.from_zero or args.resume_zero) and not (args.execute or args.validate_site):
            parser.error("PPO 零位路径需要 --execute 或 --validate-site")
        if (args.execute or prepare) and args.gripper_calibration is None:
            parser.error("PPO 现场准备和 --execute 需要 --gripper-calibration")
        if args.gripper_calibration is not None and not (args.execute or args.validate_site or prepare):
            parser.error("PPO --gripper-calibration 需要 --execute、--prepare-site 或 --validate-site")
        if args.observation_site is not None and args.gripper_calibration is None:
            parser.error("PPO --observation-site 需要 --gripper-calibration")
        if prepare and not (args.validate_site or sys.stdin.isatty()):
            parser.error("PPO 现场准备动作需要交互终端")
    if args.execute and (args.validate_site or not sys.stdin.isatty()):
        parser.error("--execute 需要现场交互终端，且不能与 --validate-site 同时使用")
    if not args.validate_site and not args.ip:
        parser.error("真机只读检查或动作验收需要 --ip")
    if args.command == "move" and not 0 < args.position_tolerance_mm <= 1.:
        parser.error("--position-tolerance-mm 必须在 (0, 1] 内")

    try:
        calibration = load_calibration(args.calibration)
        data = read_site(args.site)
        if args.command == "survey":
            print_json({"command": "survey", "calibration": str(calibration.path),
                        "calibration_sha256": calibration.checksum(), "motion_enabled": False})
            return survey(args, calibration, data)
        if args.command == "ppo":
            return run_ppo(args, calibration, data)
        if args.command == "grasp":
            requested_grasp_stages(args.until, args.checkpoint)
            site = grasp_site(data, calibration, until=args.until)
            motion, jaw = site.motion, site.gripper
        else:
            motion = motion_limits(data, calibration)
            jaw = gripper_opening_limits(data) if args.command == "open" else None
        print_json({"command": args.command, "site": str(args.site), "calibration": str(calibration.path),
                    "calibration_sha256": calibration.checksum(), "motion_enabled": args.execute})
        if args.validate_site:
            return 0

        with RealManArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms, limits=motion,
                        enable_motion=args.execute, confirm=confirm_motion if args.execute else None) as arm:
            state = arm.check_motion_ready()
            tcp = state.T_base_flange @ motion.T_flange_tcp
            print_json({"controller": arm.identity, "frames": arm.read_frames(),
                        "collision_stage": arm.read_collision_stage(), "tcp_m": tcp[:3, 3].tolist()})
            if args.command == "move":
                target_tcp_m = args.tcp
                if args.delta_base_mm is not None:
                    target_tcp_m = [current + offset/1000 for current, offset in zip(tcp[:3, 3], args.delta_base_mm)]
                motion.require_speed(args.speed_pct, arm.read_max_line_speed())
                check_tcp_path(state, motion, [target_tcp_m], joint_bounds_deg=arm.read_joint_bounds())
                print_json({"status": "plan_checked", "target_tcp_m": target_tcp_m, "speed_pct": args.speed_pct})
                if args.execute:
                    def verify_move():
                        check_tcp_path(arm.check_motion_ready(), motion, [target_tcp_m],
                                       joint_bounds_deg=arm.read_joint_bounds())

                    end = arm.move_linear_tcp(target_tcp_m, speed_pct=args.speed_pct, preflight=verify_move,
                                              position_tolerance_m=args.position_tolerance_mm/1000,
                                              report=lambda values: print_json({"status": "motion_timing", **values}))
                    print_json({"status": "move_completed",
                                "tcp_m": (end.T_base_flange @ motion.T_flange_tcp)[:3, 3].tolist()})
                return 0

            gripper = RealManGripper(arm, limits=jaw)
            jaw_state = gripper.read_state()
            print_json({"gripper": asdict(jaw_state)})
            gripper.verify_ready(jaw_state)
            if args.command == "open":
                if args.execute:
                    print_json({"status": "open_confirmed", "gripper": asdict(gripper.open_max())})
                return 0

            motion.require_speed(site.geometry.speed_pct, arm.read_max_line_speed())
            if args.checkpoint == "close":
                gripper.require_holding()
            elif args.checkpoint is not None:
                gripper.require_open()
            with RealSenseCamera(serial=calibration.camera_serial, timeout_ms=args.camera_timeout_ms) as camera:
                warm_up_vision(camera)
                localizer = RealCubeLocalizer(calibration, outline_yaw=True)

                def observe():
                    return localizer.estimate_stationary(camera, arm,
                                                         max_spread_m=site.geometry.max_target_shift_m,
                                                         require_yaw=args.checkpoint != "close")

                def observe_lift():
                    # 抬升验收比较 XYZ 位移。夹指挡住部分边时仍可检测中心，保留同样的质量门限。
                    return localizer.estimate_stationary(camera, arm, max_spread_m=site.geometry.max_target_shift_m,
                                                         require_yaw=False)

                estimate = observe()
                print_json(inspect_grasp_observation(estimate, site.geometry.table_z_base_m, calibration.cube_edge_m))
                plan = plan_grasp(estimate, site, calibration.cube_edge_m, until=args.until, start_after=args.checkpoint)
                check_tcp_path(arm.check_motion_ready(), motion, plan.waypoints.values(),
                               joint_bounds_deg=arm.read_joint_bounds())
                print_json(dict(status="plan_checked", start_after=args.checkpoint, until=args.until, **plan.report()))
                if not args.execute:
                    return 0
                result = execute_grasp(plan, site, calibration.cube_edge_m, arm, gripper, observe,
                                       until=args.until, report=print_json, start_after=args.checkpoint,
                                       observe_lift=observe_lift)
                print_json(result)
                return 2 if result["status"] == "lift_needs_visual_confirmation" else 0
    except (KeyboardInterrupt, EOFError):
        return 130
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"本次验收中止 · {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
