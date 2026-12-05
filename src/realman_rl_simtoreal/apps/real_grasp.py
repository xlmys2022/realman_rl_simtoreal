"""RealMan 直线、夹爪、传统视觉抓取与纯 PPO 抓取。默认只读。"""

import argparse
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path
import sys

import numpy as np

from ..deployment.grasp_config import (
    DEFAULT_PROFILE, GRASP_STAGES, combined_ppo_site, grasp_site, gripper_opening_limits, motion_limits,
    read_deployment_profile, read_site,
)
from ..deployment.policies import DEFAULT_PPO_CHECKPOINT, DEFAULT_REACH_CHECKPOINT, RealPPOReach, RealPPOShadow
from ..deployment.ppo_grasp import (
    LIVE_CONTROL_PERIOD_MS, LIVE_CYCLE_TOLERANCE_S, GraspSession, execute_ppo_grasp,
)
from ..deployment.ppo_preflight import (
    assess_policy_waypoints, collect_ppo_preflight, measure_stopped_lift, validate_ppo_site,
)
from ..deployment.ppo_startup import (
    plan_ppo_start, prepare_ppo_start, release_ppo_jaw_at_table, validate_observation_setup,
)
from ..deployment.real_grasp import execute_grasp, inspect_grasp_observation, plan_grasp, requested_grasp_stages
from ..hardware.cartesian_servo import PlanarWorkspace
from ..hardware.gripper import RealManGripper
from ..hardware.gripper_calibration import load_gripper_calibration
from ..hardware.realman import RealManArm
from ..hardware.realsense import RealSenseCamera
from ..hardware.workcell import check_tcp_path
from ..monitoring.run_log import DEFAULT_PPO_RUN_DIR, RunLog
from ..perception.calibration import DEFAULT_CALIBRATION, load_calibration
from ..perception.localization import RealCubeLocalizer
from ..robot.realman_config import REALMAN_TABLETOP
from ..tasks.grasp.tabletop_policy_io import JAW_WIDTH_SCALE_M
from .cli.real_hardware import add_arm_arguments, print_json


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


def survey(args, calibration, data, *, monitor=None):
    """现场限值未填完整时仍可只读核验方块与观察姿态。"""
    geometry = data.get("grasp")
    table = geometry.get("table_z_base_m") if isinstance(geometry, dict) else None
    if type(table) not in (int, float) or not isfinite(table):
        raise ValueError("实测 grasp.table_z_base_m 未填写")
    if not isfinite(args.max_spread_mm) or args.max_spread_mm <= 0:
        raise ValueError("--max-spread-mm 须为有限正数")
    with RealManArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms, monitor=monitor) as arm:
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


def run_ppo(args, calibration, data, log, *, profile, monitor=None):
    def confirm(action, details):
        log.record('confirmation_requested', action=action, details=details)
        accepted = confirm_motion(action, details)
        log.record('confirmation_answered', action=action, accepted=accepted)
        return accepted

    policy = RealPPOShadow(args.model, cycle_tolerance_s=LIVE_CYCLE_TOLERANCE_S,
                           max_skipped_cycles=None, control_period_s=args.control_period_ms / 1000, monitor=monitor)
    reach = RealPPOReach(args.reach_model, policy.start_tcp_base_m, policy.config, monitor=monitor)
    live_config = args.gripper_calibration is not None
    site = grasp_site(data, calibration, until="lift" if live_config else "open")
    regions = (site.motion,)
    planar_workspace = None
    if args.observation_site is not None:
        observation_site = grasp_site(read_site(args.observation_site), calibration, until="pregrasp")
        validate_ppo_site(policy, observation_site, calibration)
        regions = (observation_site.motion, site.motion)
        site = combined_ppo_site(site, observation_site)
        if (profile.planar_radius_m is not None and args.site.resolve() == profile.grasp_site.resolve()
                and args.observation_site.resolve() == profile.observation_site.resolve()):
            planar_workspace = PlanarWorkspace(tuple(policy.config.object_xy), profile.planar_radius_m)
            site = replace(site, motion=planar_workspace.enclose(site.motion))
            regions = (site.motion,)
    validate_ppo_site(policy, site, calibration)
    if live_config:
        if site.geometry.grasp_tcp_z_base_m + policy.config.lift_height > site.motion.workspace_max_m[2]:
            raise ValueError("现场工作空间上界未覆盖策略抬升高度")
        gaps = load_gripper_calibration(args.gripper_calibration)
        margin = policy.config.jaw_margin
        gaps.require_coverage(margin, JAW_WIDTH_SCALE_M - margin, require_commands=True)
    plan_startup = args.execute or args.plan_observation or args.prepare_site is not None
    workcell = None
    if plan_startup or args.validate_site:
        workcell = validate_observation_setup(
            policy, site, require_zero_path=args.validate_site and (args.from_zero or args.resume_zero))
    prepare_motion = None
    if args.prepare_site is not None:
        prepare_motion = motion_limits(read_site(args.prepare_site), calibration)
        prepare_motion.require_in_workspace(policy.start_tcp_base_m, "准备阶段的目标观察位")
    summary = dict(command="ppo", profile=str(args.profile.resolve()), site=str(args.site),
                   observation_site=str(args.observation_site) if args.observation_site else None,
                   prepare_site=str(args.prepare_site) if args.prepare_site else None,
                   gripper_calibration=str(args.gripper_calibration) if live_config else None,
                   auto_prepare_observation=plan_startup,
                   release_at_table=args.release_at_table,
                   prepare_from_zero=args.from_zero, resume_from_zero_path=args.resume_zero,
                   calibration=str(calibration.path), calibration_sha256=calibration.checksum(),
                   checkpoint_sha256=policy.checkpoint_sha256, reach_checkpoint_sha256=reach.checkpoint_sha256,
                   observation_tcp_base_m=policy.start_tcp_base_m.tolist(),
                   pregrasp_tcp_z_base_m=site.geometry.grasp_tcp_z_base_m + site.geometry.pregrasp_clearance_m,
                   planar_workspace_base_m=asdict(planar_workspace) if planar_workspace else None,
                   control_period_s=policy.control_period_s, max_skipped_cycles=policy.max_skipped_cycles,
                   approved_site_stage=data.get("max_grasp_stage", "lift"),
                   scope="ppo_execution_requested" if args.execute else
                         "prepare_requested" if args.prepare_site is not None and not args.plan_observation
                         and not args.validate_site else "read_only",
                   motion_enabled=(args.execute or args.prepare_site is not None)
                                  and not (args.validate_site or args.plan_observation))
    log.stage('site_validated', **summary)
    print_json(summary)
    if args.validate_site:
        log.finish('site_validated')
        return 0
    config = policy.config
    log.stage('connect_controller', controller_ip=args.ip, motion_enabled=summary["motion_enabled"])
    with RealManArm(args.ip, port=args.port, timeout_ms=args.arm_timeout_ms, limits=site.motion,
                    enable_motion=summary["motion_enabled"], confirm=confirm, monitor=monitor) as arm:
        if args.release_at_table:
            log.stage('release_at_table')
            released = release_ppo_jaw_at_table(policy, site, arm, gaps, workcell=workcell)
            log.record('jaw_released_at_table', gripper=asdict(released))
            print_json(dict(status='jaw_released_at_table', gripper=asdict(released)))
        if plan_startup:
            log.stage('traditional_route_preflight')
            route = plan_ppo_start(policy, site, arm, gaps, workcell=workcell, motion=prepare_motion,
                                   from_zero=args.from_zero, resume_zero=args.resume_zero)
            log.stage('observation_route_planned', **route.report())
            print_json(dict(status='observation_route_planned', **route.report()))
            if args.plan_observation:
                log.finish('observation_route_planned', motion_sent=False)
                return 0
            action = 'prepare_zero' if args.from_zero else 'resume_zero' if args.resume_zero else 'prepare_observation'
            log.stage('traditional_to_observation')
            prepared = prepare_ppo_start(policy, site, arm, gaps, route, action=action, record=log.record)
            log.stage('observation_pose', **prepared)
            print_json(prepared)
            if not args.execute:
                log.finish('ppo_start_prepared')
                return 0
        log.stage('observation_preflight')
        with RealSenseCamera(serial=calibration.camera_serial, width=config.vision_width,
                             height=config.vision_height, fps=REALMAN_TABLETOP.camera_fps,
                             timeout_ms=args.camera_timeout_ms) as camera:
            if args.execute:
                session = GraspSession(policy, site, arm, camera, gaps, warm_up=warm_up_vision,
                                       workspace_regions=regions, planar_workspace=planar_workspace,
                                       record=log.record, monitor=monitor)
                report = execute_ppo_grasp(policy, session, site.motion, confirm, reach=reach, log=log)
                report["motion_sent"] = session.servo.motion_sent
                report["feedback_slots_skipped"] = session.servo.feedback.skipped_cycles
                if report["status"] == "hold_estimated_requires_independent_confirmation":
                    log.stage('stopped_lift_audit')
                    try:
                        report["lift_audit"] = measure_stopped_lift(policy, site, arm, session.servo.gripper,
                                                                   camera, session.lift_cube_center)
                    except (RuntimeError, ValueError, OSError) as exc:
                        report["lift_audit"] = dict(status='lift_measurement_unavailable', detail=str(exc))
            else:
                gripper = RealManGripper(arm, limits=site.gripper)
                report = collect_ppo_preflight(policy, site, calibration, arm, gripper, camera,
                                               warm_up=warm_up_vision)
                if report["final_frame_accepted"]:
                    targets, workspace_rejections = assess_policy_waypoints(
                        site, regions, report["final_cube_center_base_m"],
                        lift_height_m=config.lift_height if live_config else None)
                    report["planned_targets"] = targets
                    report["estimated_pregrasp_tcp_base_m"] = targets["pregrasp_tcp_base_m"]
                    report["start_rejections"].extend(workspace_rejections)
                    if not report["start_rejections"]:
                        try:
                            reach.check_target(np.asarray(targets["pregrasp_tcp_base_m"]))
                        except ValueError as exc:
                            report["start_rejections"].append(str(exc))
                if live_config:
                    report["measured_gripper_gap_command_mapping"] = True
    print_json(report)
    if args.execute:
        if report["status"] == "hold_estimated_requires_independent_confirmation" and report["motion_sent"]:
            log.stage('physical_confirmation', result=report)
            lift_height = config.lift_height if config.success_height is None else config.success_height
            minimum_mm = (lift_height - config.height_tolerance) * 1000
            prompt = (f"独立确认方块底面离台至少 {minimum_mm:g} mm 并稳定保持 {config.hold_seconds:g} 秒后"
                      "输入 LIFT_CONFIRMED，回车结束 > ")
            if input(prompt).strip() == "LIFT_CONFIRMED":
                log.finish('physical_grasp_confirmed_by_operator', result=report, physical_success=True)
                print_json({"status": "physical_grasp_confirmed_by_operator", "physical_success": True})
                return 0
        log.finish(report["status"], result=report)
        return 2
    log.finish(report["status"], result=report)
    return 0 if not report["start_rejections"] else 2


def _communication_publisher(args):
    if args.monitor_socket is None or args.validate_site:
        return None
    try:
        from ..monitoring.communication_monitor import CommunicationPublisher

        period_s = args.control_period_ms / 1000 if args.command == "ppo" and args.execute else None
        return CommunicationPublisher(args.monitor_socket, ip=args.ip, stage=args.command, period_s=period_s)
    except Exception as exc:
        print(f"无法启动通信监控 · {exc}", file=sys.stderr)
        return None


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
    ppo = commands.add_parser("ppo", help="预检或执行从默认观察位开始的 PPO Reach 与 PPO Lift")
    ppo.add_argument("--lift-model", "--model", dest="model", type=Path, default=DEFAULT_PPO_CHECKPOINT)
    ppo.add_argument("--reach-model", type=Path, default=DEFAULT_REACH_CHECKPOINT)
    ppo.add_argument("--control-period-ms", type=int, default=LIVE_CONTROL_PERIOD_MS,
                     help="真机 SDK 采样和下发周期，50–100 ms，默认 100 ms")
    ppo.add_argument("--run-dir", type=Path, default=DEFAULT_PPO_RUN_DIR, help="每次运行的共享日志目录")
    ppo.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="现场标定及工位限值清单")
    ppo.add_argument("--observation-site", type=Path, help="可与低位抓取配置一同使用的已验收观察位工作空间")
    preparation = ppo.add_mutually_exclusive_group()
    preparation.add_argument("--prepare-site", type=Path, help="可选的启动工作空间约束，单独使用时只到观察位")
    preparation.add_argument("--from-zero", action="store_true", help="显式核对当前为六轴零位")
    preparation.add_argument("--resume-zero", action="store_true", help="从已预检的零位关节路径停点继续到观察位")
    ppo.add_argument("--gripper-calibration", type=Path, help="现场实测的夹爪回读和位置指令标定 JSON")
    ppo.add_argument("--validate-site", action="store_true", help="仅校验文件，离线退出")
    ppo.add_argument("--plan-observation", action="store_true", help="读取当前真机位姿并生成到观察位的关节路径")
    ppo.add_argument("--release-at-table", action="store_true", help="确认后先在台面夹持高度原位张开，再回观察位")
    ppo.add_argument("--execute", action="store_true", help="由现场操作员在终端确认后执行一个回合")
    for vision_command in (grasp, survey_pose, ppo):
        vision_command.add_argument("--camera-timeout-ms", type=int, default=2000)
    for command in (move, open_jaw, grasp, survey_pose, ppo):
        add_arm_arguments(command, required=command is survey_pose)
        command.add_argument("--monitor-socket", type=Path, help="向同机 Communication Monitor 发布事件（默认关闭）")
        command.add_argument("--site", type=Path, required=command is not ppo,
                             help="经现场验收的抓取 JSON，PPO 默认使用当前工位配置")
        command.add_argument("--calibration", type=Path, default=None if command is ppo else DEFAULT_CALIBRATION)
    for command in (move, open_jaw, grasp):
        command.add_argument("--validate-site", action="store_true", help="仅校验文件，离线退出")
        command.add_argument("--execute", action="store_true", help="启用动作提示，仍须逐条人工确认")

    args = parser.parse_args(argv)
    if args.command == "ppo":
        try:
            profile = read_deployment_profile(args.profile)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        args.calibration = args.calibration or profile.calibration
        if args.site is None:
            args.site = profile.grasp_site
            args.observation_site = args.observation_site or profile.observation_site
            args.gripper_calibration = args.gripper_calibration or profile.gripper_calibration
        if not 50 <= args.control_period_ms <= 100:
            parser.error("PPO --control-period-ms 必须在 50–100 内")
        if args.release_at_table and (not args.execute or args.plan_observation or args.from_zero or args.resume_zero):
            parser.error("--release-at-table 需要 --execute 从台面夹持停点启动")
        prepare = args.prepare_site is not None or args.from_zero or args.resume_zero
        if args.plan_observation and (args.execute or args.validate_site):
            parser.error("PPO --plan-observation 是独立的真机只读检查")
        if (args.from_zero or args.resume_zero) and not (args.execute or args.validate_site or args.plan_observation):
            parser.error("PPO 零位路径需要 --execute、--plan-observation 或 --validate-site")
        if (args.execute or prepare or args.plan_observation) and args.gripper_calibration is None:
            parser.error("PPO 现场准备和路径规划需要 --gripper-calibration")
        if args.observation_site is not None and args.gripper_calibration is None:
            parser.error("PPO --observation-site 需要 --gripper-calibration")
        if prepare and not (args.validate_site or args.plan_observation or sys.stdin.isatty()):
            parser.error("PPO 现场准备动作需要交互终端")
    if args.execute and (args.validate_site or not sys.stdin.isatty()):
        parser.error("--execute 需要现场交互终端，且不能与 --validate-site 同时使用")
    if not args.validate_site and not args.ip:
        parser.error("真机只读检查或动作验收需要 --ip")
    if args.command == "move" and not 0 < args.position_tolerance_mm <= 1.:
        parser.error("--position-tolerance-mm 必须在 (0, 1] 内")

    monitor = _communication_publisher(args)
    log = None
    try:
        if args.command == "ppo":
            log = RunLog(args.run_dir, monitor=monitor)
            log.stage('configuration')
            print_json({"ppo_run_summary": str(log.summary_path)})
        calibration = load_calibration(args.calibration)
        data = read_site(args.site)
        if args.command == "survey":
            print_json({"command": "survey", "calibration": str(calibration.path),
                        "calibration_sha256": calibration.checksum(), "motion_enabled": False})
            return survey(args, calibration, data, monitor=monitor)
        if args.command == "ppo":
            return run_ppo(args, calibration, data, log, profile=profile, monitor=monitor)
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
                        enable_motion=args.execute, confirm=confirm_motion if args.execute else None,
                        monitor=monitor) as arm:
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
                    measured_tcp = (end.T_base_flange @ motion.T_flange_tcp)[:3, 3].tolist()
                    print_json({"status": "move_completed", "tcp_m": measured_tcp})
                    if monitor is not None:
                        monitor.note("move_completed", tcp_base_m=measured_tcp, target_tcp_base_m=target_tcp_m)
                return 0

            gripper = RealManGripper(arm, limits=jaw)
            jaw_state = gripper.read_state()
            print_json({"gripper": asdict(jaw_state)})
            gripper.verify_ready(jaw_state)
            if args.command == "open":
                if args.execute:
                    opened = asdict(gripper.open_max())
                    print_json({"status": "open_confirmed", "gripper": opened})
                    if monitor is not None:
                        monitor.note("open_confirmed", gripper=opened)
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

                def report_grasp(values):
                    print_json(values)
                    monitor.note("traditional_stage_completed", **values)

                result = execute_grasp(plan, site, calibration.cube_edge_m, arm, gripper, observe,
                                       until=args.until, report=print_json if monitor is None else report_grasp,
                                       start_after=args.checkpoint,
                                       observe_lift=observe_lift)
                print_json(result)
                return 2 if result["status"] == "lift_needs_visual_confirmation" else 0
    except (KeyboardInterrupt, EOFError):
        if log is not None:
            log.finish('interrupted')
        return 130
    except (RuntimeError, OSError, ValueError) as exc:
        if log is not None:
            log.finish('failed', error=str(exc), error_type=type(exc).__name__)
        elif monitor is not None:
            monitor.note("control_rejected", error_type=type(exc).__name__, reason=str(exc))
        print(f"本次验收中止 · {exc}", file=sys.stderr)
        return 1
    finally:
        if monitor is not None:
            monitor.close()
