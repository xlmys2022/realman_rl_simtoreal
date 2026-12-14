# 目录与文件地图

## 主线入口

- 训练和评估入口在 `scripts/train` 与 `scripts/evaluate`。桌面训练由 `apps/training/tabletop_cartesian.py` 管理，独立回放在 `evaluation/grasp.py`。
- 插入任务使用 `tasks/insertion/` 定义几何与策略接口，`robot/control/insertion.py` 合成动作，`tasks/insertion/env.py` 推进回合。运行命令见 [插入验证](../experiments/validation/INSERTION_VALIDATION.md)。
- 现场命令从 `scripts/deploy/grasp_real_cube.py` 进入 `apps/deployment/main.py`，再经同目录的 `ppo_startup.py`、`ppo_preflight.py`、`ppo_grasp.py` 和 `policies.py` 完成准备、预检和策略交接。
- `hardware/sdk.py` 持有唯一控制器句柄。`hardware/communication.py` 负责节拍与缺测恢复，`hardware/cartesian_servo.py` 负责有界下发和反馈确认。
- `tasks/grasp/policy_io.py` 和 `tasks/reach/observation.py` 定义策略数据契约。`common/monitoring/run_log.py` 写运行事件，`common/monitoring/communication.py` 提供只读诊断及统计。
- SDK 通信监控、HSV 标定和末端负载辨识的独立入口见 [工具说明](../tools/README.md)。
- 完整职责和依赖见 [架构](architecture.md)，历史入口见 [实验归档](../experiments/README.md)。

## 完整项目目录

列出源码、脚本、配置、资产、文档和测试中的全部文件。`outputs` 显示产物分类，所属检查点见 [模型与日志](OUTPUTS.md)。

```text
realman_rl_simtoreal/
├── assets/
│   ├── grippers/
│   │   └── eg2_4c2/
│   │       ├── upstream/
│   │       │   ├── meshes/
│   │       │   │   ├── 4C2_baselink.STL
│   │       │   │   ├── 4C2_Link1.STL
│   │       │   │   ├── 4C2_Link2.STL
│   │       │   │   ├── 4C2_Link3.STL
│   │       │   │   ├── 4C2_Link4.STL
│   │       │   │   ├── 4C2_Link5.STL
│   │       │   │   └── 4C2_Link6.STL
│   │       │   ├── EG2-4C2.csv
│   │       │   ├── EG2-4C2.urdf
│   │       │   ├── LICENSE
│   │       │   ├── package.xml
│   │       │   ├── Readme.txt
│   │       │   └── RMU01020 V1.0.0 End Effector Adapter Plate EG2-4C2.pdf
│   │       ├── eg2_4c2.xml
│   │       ├── eg2_4c2_mujoco.urdf
│   │       ├── rml63_eg2_4c2.xml
│   │       ├── SOURCE.md
│   │       └── upstream_manifest.json
│   ├── robots/
│   │   └── rml63/
│   │       ├── upstream/
│   │       │   ├── meshes/
│   │       │   │   ├── base_link.STL
│   │       │   │   ├── link_1.STL
│   │       │   │   ├── link_2.STL
│   │       │   │   ├── link_3.STL
│   │       │   │   ├── link_4.STL
│   │       │   │   ├── link_5.STL
│   │       │   │   └── link_6.STL
│   │       │   ├── urdf/
│   │       │   │   └── RML63II-6FB.urdf
│   │       │   ├── LICENSE
│   │       │   └── package.xml
│   │       ├── rml63_dynamics.xml
│   │       ├── rml63_mujoco.urdf
│   │       ├── scene.xml
│   │       ├── SHA256SUMS
│   │       └── SOURCE.md
│   └── scenes/
│       ├── grasp_contact.xml
│       ├── insertion.xml
│       ├── tabletop_cartesian.xml
│       ├── tabletop_cartesian_realman.xml
│       └── tabletop_pick.xml
├── configs/
│   ├── realman/
│   │   ├── calibration/
│   │   │   ├── calibration.20261127.json
│   │   │   ├── calibration.example.json
│   │   │   ├── cube_hsv.json
│   │   │   └── gripper_gap.onsite_ppo.json
│   │   ├── workcell/
│   │   │   ├── grasp_site.example.json
│   │   │   ├── grasp_site.onsite_grasp_lift_20261127.json
│   │   │   └── grasp_site.onsite_pregrasp_20261127.json
│   │   └── deployment.json
│   └── README.md
├── docs/
│   ├── architecture.md
│   ├── FILE_MAP.md
│   ├── OUTPUTS.md
│   ├── realman_ppo_deployment.md
│   └── REFACTOR_REPORT.md
├── experiments/
│   ├── legacy/
│   │   ├── bc.py
│   │   ├── collect_reach_demonstrations.py
│   │   ├── diagnose_reach_rewards.py
│   │   ├── evaluate_bc_reach.py
│   │   ├── evaluate_ppo_grasp_lift.py
│   │   ├── evaluate_ppo_tabletop.py
│   │   ├── grasp_lift_ppo.py
│   │   ├── manual_structure_regression.py
│   │   ├── probe_ppo_goals.py
│   │   ├── render_joint_flow.py
│   │   ├── render_ppo_tabletop.py
│   │   ├── tabletop_joint_ppo.py
│   │   ├── tabletop_joint_task.py
│   │   ├── tabletop_pick_env.py
│   │   ├── train_bc_reach.py
│   │   ├── train_joint_flow.py
│   │   ├── train_lift_flow.py
│   │   ├── train_ppo_grasp_lift.py
│   │   └── train_ppo_tabletop.py
│   ├── notes/
│   │   ├── ARCHITECTURE_BEFORE_REFACTOR.md
│   │   ├── ARCHITECTURE_PRE_RESTRUCTURE.md
│   │   ├── FILE_MAP_PRE_RESTRUCTURE.md
│   │   ├── OUTPUTS_PRE_RESTRUCTURE.md
│   │   ├── README.md
│   │   ├── README_BEFORE_REFACTOR.md
│   │   ├── README_PRE_RESTRUCTURE.md
│   │   ├── realman_deployment.md
│   │   ├── realman_installation.md
│   │   ├── realman_ppo_deployment.md
│   │   ├── realman_ppo_transfer.md
│   │   ├── realman_visual_grasp.md
│   │   ├── tabletop_cartesian.md
│   │   └── tabletop_vision.md
│   ├── realman/
│   │   ├── configs/
│   │   │   ├── calibration.20261126.json
│   │   │   ├── calibration.local.json
│   │   │   ├── cube_hsv.json
│   │   │   ├── grasp_site.local.json
│   │   │   ├── grasp_site.onsite_C_lift.json
│   │   │   ├── grasp_site.onsite_close_20261127.json
│   │   │   ├── grasp_site.onsite_descend_20261127.json
│   │   │   ├── grasp_site.onsite_lift_20261127.json
│   │   │   └── grasp_site.onsite_ppo_prepare_20261130.json
│   │   └── hand_eye_calibration-main.zip
│   ├── validation/
│   │   ├── BC_REACH_VALIDATION.md
│   │   ├── CONTROL_VALIDATION.md
│   │   ├── DYNAMICS_VALIDATION.md
│   │   ├── evaluation_refactor_checks.json
│   │   ├── EVALUATION_REFACTOR_VALIDATION.md
│   │   ├── GRASP_CONTACT_VALIDATION.md
│   │   ├── GRIPPER_VALIDATION.md
│   │   ├── INSERTION_VALIDATION.md
│   │   ├── KINEMATICS_VALIDATION.md
│   │   ├── PPO_GOAL_CONDITIONED_VALIDATION.md
│   │   ├── PPO_RANDOM_REACH_VALIDATION.md
│   │   ├── PPO_REACH_VALIDATION.md
│   │   ├── project_organization_checks.json
│   │   ├── PROJECT_ORGANIZATION_REFACTOR.md
│   │   ├── PURE_REACH_VALIDATION.md
│   │   ├── REACH_ENV_VALIDATION.md
│   │   ├── REACH_FETCH_OBSERVATION_VALIDATION.md
│   │   ├── REACH_REWARD_OPTIMIZATION_VALIDATION.md
│   │   ├── REACH_TASK_VALIDATION.md
│   │   ├── README.md
│   │   ├── REALMAN_IK_VALIDATION.md
│   │   ├── REALMAN_KINEMATICS_VALIDATION.md
│   │   ├── REFACTOR_VALIDATION.md
│   │   ├── SAC_BC_INIT_VALIDATION.md
│   │   ├── SAC_DIAGNOSTICS_VALIDATION.md
│   │   ├── SAC_REACH_VALIDATION.md
│   │   ├── SRC_LAYOUT_REFACTOR_VALIDATION.md
│   │   ├── STRUCTURE_AUDIT.md
│   │   ├── STRUCTURE_REFACTOR_EVIDENCE.json
│   │   ├── STRUCTURE_REFACTOR_VALIDATION.md
│   │   ├── TABLETOP_CARTESIAN_VALIDATION.md
│   │   ├── TABLETOP_PPO_VALIDATION.md
│   │   ├── TABLETOP_VISION_VALIDATION.md
│   │   └── VALIDATION.md
│   └── README.md
├── outputs/
│   ├── calibration/
│   ├── grasp/
│   ├── imitation/
│   ├── insertion/
│   ├── reach/
│   ├── README.md
│   ├── simulation/
│   ├── validation/
│   └── vision/
├── scripts/
│   ├── demos/
│   │   ├── control_ee.py
│   │   ├── control_joints.py
│   │   ├── demo_gripper.py
│   │   ├── demo_vision_grasp.py
│   │   ├── detect_tabletop_cube.py
│   │   ├── move_to_observation_pose.py
│   │   ├── render_insertion.py
│   │   ├── render_ppo_tabletop_cartesian.py
│   │   ├── run_grasp_contact_cases.py
│   │   ├── run_grasp_lift.py
│   │   └── view_robot.py
│   ├── deploy/
│   │   └── grasp_real_cube.py
│   ├── diagnostics/
│   │   ├── audit_realman_vision.py
│   │   ├── audit_realsense_board_depth.py
│   │   ├── check_realman_arm.py
│   │   ├── check_realman_communication.py
│   │   ├── check_realsense.py
│   │   ├── compare_controllers.py
│   │   ├── compare_fk.py
│   │   ├── compare_ik.py
│   │   ├── locate_real_cube.py
│   │   ├── probe_reach_env.py
│   │   ├── replay_real_ppo_shadow.py
│   │   ├── smoke_reach_env.py
│   │   ├── validate_insertion.py
│   │   ├── validate_realman_tabletop.py
│   │   └── validate_realman_transfer.py
│   ├── evaluate/
│   │   ├── analyze_reach_results.py
│   │   ├── evaluate_ppo_insertion.py
│   │   ├── evaluate_ppo_reach.py
│   │   ├── evaluate_ppo_tabletop_cartesian.py
│   │   └── evaluate_reach_baselines.py
│   ├── models/
│   │   ├── build_dynamics_model.py
│   │   ├── build_grasp_scene.py
│   │   ├── build_gripper_model.py
│   │   ├── build_insertion_scene.py
│   │   ├── build_tabletop_cartesian_scene.py
│   │   ├── build_tabletop_scene.py
│   │   └── inspect_model.py
│   ├── plots/
│   │   ├── plot_ppo_training.py
│   │   └── plot_tabletop_comparison.py
│   └── train/
│       ├── train_ppo_insertion.py
│       ├── train_ppo_reach.py
│       └── train_ppo_tabletop_cartesian.py
├── src/
│   └── realman_rl_simtoreal/
│       ├── apps/
│       │   ├── cli/
│       │   │   ├── __init__.py
│       │   │   ├── real_hardware.py
│       │   │   ├── tabletop_cartesian.py
│       │   │   └── tabletop_installation.py
│       │   ├── deployment/
│       │   │   ├── __init__.py
│       │   │   ├── grasp_config.py
│       │   │   ├── main.py
│       │   │   ├── policies.py
│       │   │   ├── ppo_grasp.py
│       │   │   ├── ppo_preflight.py
│       │   │   ├── ppo_startup.py
│       │   │   └── real_grasp.py
│       │   ├── training/
│       │   │   ├── __init__.py
│       │   │   ├── insertion.py
│       │   │   ├── reach.py
│       │   │   └── tabletop_cartesian.py
│       │   ├── visualization/
│       │   │   ├── __init__.py
│       │   │   ├── insertion.py
│       │   │   ├── real_rgbd.py
│       │   │   ├── tabletop_cartesian.py
│       │   │   ├── viewer.py
│       │   │   └── vision_grasp.py
│       │   └── __init__.py
│       ├── common/
│       │   ├── monitoring/
│       │   │   ├── __init__.py
│       │   │   ├── communication.py
│       │   │   ├── communication_monitor.py
│       │   │   ├── rollout.py
│       │   │   └── run_log.py
│       │   ├── __init__.py
│       │   ├── artifacts.py
│       │   ├── demo_helpers.py
│       │   ├── metrics.py
│       │   └── paths.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── baselines.py
│       │   ├── grasp.py
│       │   ├── grasp_lift.py
│       │   ├── insertion.py
│       │   ├── metrics.py
│       │   └── reach.py
│       ├── hardware/
│       │   ├── vendor/
│       │   │   ├── __init__.py
│       │   │   ├── realman_fk.py
│       │   │   └── realman_ik.py
│       │   ├── __init__.py
│       │   ├── cartesian_servo.py
│       │   ├── communication.py
│       │   ├── gripper.py
│       │   ├── gripper_calibration.py
│       │   ├── realman.py
│       │   ├── realsense.py
│       │   ├── safety.py
│       │   ├── sdk.py
│       │   └── workcell.py
│       ├── rl/
│       │   ├── algorithms/
│       │   │   ├── __init__.py
│       │   │   ├── ppo_grasp.py
│       │   │   ├── ppo_insertion.py
│       │   │   └── ppo_reach.py
│       │   ├── common/
│       │   │   ├── __init__.py
│       │   │   ├── artifacts.py
│       │   │   ├── env_factory.py
│       │   │   ├── inference.py
│       │   │   └── logging.py
│       │   ├── policies/
│       │   │   ├── __init__.py
│       │   │   ├── cartesian.py
│       │   │   ├── geometric.py
│       │   │   ├── joint.py
│       │   │   ├── reach_grasp.py
│       │   │   └── vision.py
│       │   ├── __init__.py
│       │   ├── cartesian_policy.py
│       │   ├── cartesian_reach_policy.py
│       │   ├── ppo.py
│       │   ├── ppo_cartesian.py
│       │   ├── ppo_insertion.py
│       │   ├── ppo_tabletop.py
│       │   └── vision_policy.py
│       ├── robot/
│       │   ├── control/
│       │   │   ├── __init__.py
│       │   │   ├── cartesian.py
│       │   │   ├── insertion.py
│       │   │   ├── joint_path.py
│       │   │   └── kinematics.py
│       │   ├── model/
│       │   │   ├── __init__.py
│       │   │   ├── geometry.py
│       │   │   ├── gripper.py
│       │   │   ├── observation_poses.py
│       │   │   ├── realman_config.py
│       │   │   └── state.py
│       │   ├── perception/
│       │   │   ├── __init__.py
│       │   │   ├── calibration.py
│       │   │   ├── hand_eye_audit.py
│       │   │   ├── localization.py
│       │   │   ├── rgbd.py
│       │   │   ├── rgbd_recording.py
│       │   │   └── z_reference.py
│       │   └── __init__.py
│       ├── simulation/
│       │   ├── devices/
│       │   │   ├── __init__.py
│       │   │   ├── camera_geometry.py
│       │   │   ├── mujoco_gripper.py
│       │   │   └── mujoco_rgbd_camera.py
│       │   ├── motion/
│       │   │   ├── __init__.py
│       │   │   ├── cartesian_controller.py
│       │   │   ├── staged_grasp_controller.py
│       │   │   └── traditional_ee_control.py
│       │   ├── physics/
│       │   │   ├── __init__.py
│       │   │   ├── grasp_contact.py
│       │   │   ├── grasp_metrics.py
│       │   │   ├── insertion_contact.py
│       │   │   ├── joint_control.py
│       │   │   ├── model.py
│       │   │   └── tabletop_model.py
│       │   ├── runtime/
│       │   │   ├── __init__.py
│       │   │   ├── insertion.py
│       │   │   ├── observation_startup.py
│       │   │   └── tabletop.py
│       │   └── __init__.py
│       ├── tasks/
│       │   ├── grasp/
│       │   │   ├── __init__.py
│       │   │   ├── config.py
│       │   │   ├── env.py
│       │   │   ├── lift.py
│       │   │   ├── lift_env.py
│       │   │   ├── policy_io.py
│       │   │   ├── reward.py
│       │   │   └── vision_env.py
│       │   ├── insertion/
│       │   │   ├── __init__.py
│       │   │   ├── config.py
│       │   │   ├── env.py
│       │   │   ├── geometry.py
│       │   │   ├── policy_io.py
│       │   │   └── reward.py
│       │   ├── reach/
│       │   │   ├── __init__.py
│       │   │   ├── config.py
│       │   │   ├── env.py
│       │   │   ├── observation.py
│       │   │   ├── reward.py
│       │   │   ├── sequence_env.py
│       │   │   └── wrappers.py
│       │   ├── __init__.py
│       │   └── factory.py
│       └── __init__.py
├── tests/
│   ├── fixtures/
│   │   ├── reach_env_legacy_contract.json
│   │   ├── reach_legacy_policy_predictions.json
│   │   ├── reach_reward_legacy_values.json
│   │   ├── reach_terminate_04a.json
│   │   └── refactor_contracts.json
│   ├── test_bc_reach.py
│   ├── test_cartesian_learning.py
│   ├── test_evaluation.py
│   ├── test_fetch_observation.py
│   ├── test_fk_comparison.py
│   ├── test_goal_conditioned_reach.py
│   ├── test_grasp_contact.py
│   ├── test_grasp_lift.py
│   ├── test_gravity_compensation.py
│   ├── test_gripper.py
│   ├── test_ik_comparison.py
│   ├── test_insertion_env.py
│   ├── test_insertion_task.py
│   ├── test_joint_control.py
│   ├── test_kinematics.py
│   ├── test_package.py
│   ├── test_ppo_grasp.py
│   ├── test_ppo_grasp_orchestration.py
│   ├── test_ppo_random_reach.py
│   ├── test_ppo_reach.py
│   ├── test_pure_reach_training.py
│   ├── test_reach_boundaries.py
│   ├── test_reach_env.py
│   ├── test_reach_progress_reward.py
│   ├── test_reach_task.py
│   ├── test_reach_transform.py
│   ├── test_real_calibration_vision.py
│   ├── test_real_gripper_calibration.py
│   ├── test_real_ppo_preflight.py
│   ├── test_real_ppo_shadow.py
│   ├── test_real_ppo_telemetry.py
│   ├── test_real_z_reference.py
│   ├── test_realman_hardware.py
│   ├── test_realman_installation.py
│   ├── test_realman_policy_io.py
│   ├── test_realman_visual_grasp.py
│   ├── test_realsense_hardware.py
│   ├── test_refactor_contracts.py
│   ├── test_rgbd_vision.py
│   ├── test_sequence_reach.py
│   ├── test_tabletop_cartesian.py
│   ├── test_tabletop_evaluation.py
│   ├── test_tabletop_pick.py
│   ├── test_tabletop_runtime.py
│   └── test_wide_reach.py
├── tools/
│   ├── communication_monitor.py
│   ├── calibrate_cube_hsv.py
│   ├── identify_realman_payload.py
│   └── README.md
├── .gitignore
├── pyproject.toml
├── README.md
├── requirements-hardware.txt
├── requirements-rl.txt
├── requirements-vendor.txt
├── requirements-vision.txt
└── requirements.txt
```
