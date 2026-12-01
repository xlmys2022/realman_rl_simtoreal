# RealMan 纯 PPO 真机交接

部署源是 `pure_transfer_seed19609_initial_rgbd_contact/checkpoints/step_00008192/model.zip`。实际受测文件的 SHA-256 为 `b6040cdc743306329d552164b8263dac1af57b4ceaa9d2cab64dc4fe9a2d205e`。训练保存的网络、观测字段、动作契约及标定哈希由原加载器核对。影子运行再核对模型参数摘要与已完成的训练步数。默认读取上述本机训练模型。[训练与仿真验收](realman_ppo_transfer.md)

## PPO 抓取入口

`grasp_real_cube.py ppo` 默认只读。`--execute` 在现场终端经操作员输入 `PPO_GRASP` 后执行一次回合。入口沿用 `Base / Grip_plus`、D435 配对、冻结的 PPO 检查点和现场 `MotionLimits`。观察位使用此前保存的固定俯视位姿，初始夹距为 60 ± 1 mm。确认和首帧采集期间，夹爪保持停稳，标定后夹距变化至多 0.5 mm。

`execute_ppo_grasp` 在确认后复核现场状态，采集最后一张通过检测和配对的起始帧。之后每 50 ms 由 PPO 更新 TCP 和夹距参考。机械臂使用原 `rm_movel` 低速接口，每次最多有一条无交融的亚毫米直线。夹爪通过 RealMan SDK 的 `rm_set_gripper_position` 和 `rm_get_gripper_state` 执行和读回。同一连接读回实际关节、TCP 和夹距。机械臂在途时保留上次参考，结束或故障时停止新动作。方块离台至少 28 mm 并稳定保持 2 秒，须由操作员独立观察后输入 `LIFT_CONFIRMED`。

```bash
SITE=assets/calibration/realman/grasp_site.onsite_pregrasp_20261127.json
python -I scripts/demos/grasp_real_cube.py ppo --site "$SITE" --validate-site
python -I scripts/demos/grasp_real_cube.py ppo --site "$SITE" --ip 192.168.1.18
```

将方块放回传统抓取的低位工位，中心约为 Base X 329 mm、Y −21.7 mm。空爪在净空高位从较大开口合到 `835` 并停稳，实测曲线对应约 60 mm。用原示教路径返回固定俯视位。实机该点的 `Grip_plus` Base TCP 为 `(316.574, −9.144, 45.967)` mm，J1–J6 为 `(-2.690, 1.259, 95.732, 0.851, 82.904, -95.506)°`。确认提示会显示两个范围和张开曲线的来源。每段实际命令均须完整落在其中一个范围内。[实机俯视位回读](../outputs/validation/realman_installation/onsite_grasp_outline_live_20261127.json)

```bash
PPO_OBS=assets/calibration/realman/grasp_site.onsite_pregrasp_20261127.json
PPO_SITE=assets/calibration/realman/grasp_site.onsite_grasp_lift_20261127.json
PPO_JAW=assets/calibration/realman/gripper_gap.onsite_ppo.json
python -I scripts/demos/grasp_real_cube.py ppo --observation-site "$PPO_OBS" --site "$PPO_SITE" \
  --gripper-calibration "$PPO_JAW" --ip 192.168.1.18 --execute
```

从示教器的六轴零位开始时，在执行命令中加入 `--from-zero`。程序复用训练保存的零位到观察位关节路径及现有工位碰撞预检。操作员确认整个扫掠区有净空后输入 `PREPARE_ZERO`，由 SDK 以 2% 速度执行关节运动，传统启动阶段的 TCP 限速为 100 mm/s。到位后仍须输入 `PPO_GRASP`。单次视觉 PPO 回合连续输出 Reach 和夹爪动作。终端的 `ppo_reach_arrival` 记录开口能通过方块、TCP 已到低位夹持高度上方且 XY 误差进入现场限值的首条回读。[RealMan 关节运动接口](https://develop.realman-robotics.com/en/robot/apipython/classes/movePlan/)

零位启动中途停止时，`--resume-zero` 用于沿原路径续行。程序核对实测关节与路径的各轴偏差在 0.05° 以内，检查剩余路径，由操作员输入 `RESUME_ZERO` 后继续。关节和 TCP 速度使用 120 ms 短窗内的位移估计，超限时报出对应的实测速度。

从 2026-11-30 提供的近端位姿 `(378.155, −20.999, 27.645) mm` 准备时，可在上面的命令中加入 `--prepare-site assets/calibration/realman/grasp_site.onsite_ppo_prepare_20261130.json`。终端先要求确认空爪的 `PREPARE_JAW`，再确认 `PREPARE_POSE`。准备阶段按 1% 速度走向检查点的 TCP 和腕姿，核对整段路径及实测反馈。

准备完成后重新连接，按原观察位和低位工位范围提示 `PPO_GRASP`。也可单独使用 `--prepare-site`，到达观察位后退出。准备配置只包含从这次近端位姿到俯视观察位的范围。[准备范围](../assets/calibration/realman/grasp_site.onsite_ppo_prepare_20261130.json) · [RealMan 直线位姿接口](https://develop.realman-robotics.com/en/robot/apipython/classes/movePlan/)

## 每个周期的数据

- 观察位静止、曝光预热后，最多采集 20 张对齐 RGB-D 帧。连续 5 帧均有中心和边方向，且中心离散在工位限值 3 mm 以内时，锁存其中的最新帧。视觉使用现有手眼链和 `base_leveling`，本体 TCP、控制器参考及动作保持控制器 Base 坐标。首帧后，仍以本体量更新 29 维观测。
- 策略检测器缺测或方块高度超限时，从同一帧复用传统顶面估计。顶面候选只使用台面上方 20 ± 3 mm 内的实测深度点，仍须满足深度支持、尺寸及连续帧检查。
- 按 50 ms 网格发布本体样本，时间戳是主机单调时钟上的实际发布时间。提前查询臂爪，配对窗口和发布时样本年龄均须在 50 ms 内，两次读回的时间中点相差至多 25 ms。TCP 和夹距速度各用原始读回时间计算。发布迟到容差为 20 ms。
- 按最近的 SDK 回执时延为下一对反馈预留时间。剩余预算不足时，执行层保持对应设备上次接受的目标，下一周期根据新反馈重新推理。
- 回包无法按时配对或只有夹爪状态查询超时时，最多跳过连续两个节拍。夹爪超时后丢弃首个成功回包，等新配对通过时按原 50 ms 网格恢复推理并重新累计持物时间。首个配对也按这个次数补采，并核对首帧有效期。超过连续缺测限值、其他 SDK 通信错误、时间倒序或夹持估计失效时结束回合。
- 连接、静止预检和首帧定位使用 `--arm-timeout-ms`，默认 500 ms。实时阶段的 SDK 接收超时为 50 ms，夹爪状态查询可等 70 ms，确认阶段的配置可进一步限制这些值。止停时恢复通常的接收期限，最长 500 ms。核对两次确认快照中的碰撞等级，PPO 运行中每 250 ms 复核等级，每个周期继续检查控制器轨迹和臂爪反馈。[RealMan SDK 接收超时](https://develop.realman-robotics.com/robot/apipython/classes/roboticArm/)
- 归一化与仿真共用。网络输出 Base XYZ 增量和夹距增量，先按原 Box 裁剪。XYZ 用检查点的 1 mm 满幅尺度，合成请求限于 0.25 mm/周期。夹距增量满幅 1.5 mm，逻辑参考按 2.000–64.217 mm 裁剪，复位参考为 60 mm。逻辑参考持续积累，量化后的夹距变化超过 0.5 mm 时才下发。每条位置指令须看到新的位置回读并确认到位，或看到力控停稳。
- 影子输出保留裁剪前动作、裁剪后动作、米制请求和 IK 前候选位置。候选和仿真共用 0.8 笛卡尔平滑、5 mm 参考滞后和仿真工作空间限幅。真机底层须独立核对现场工作空间、关节约束、固定腕姿及实际 IK 接受比例。软件根据夹距与 TCP 得出的保持完成标记需要独立实物核对。稳定夹距也可能伴随方块滑移。

## 已验收阶段

2026-12-01 现场从零位轨迹停点以 2% 续行，到达 Base / Grip_plus 观察位。到位 TCP 为 `(315.949, −9.073, 45.723)` mm，夹爪回读 834，对应 59.95 mm。随后相机识别的方块中心距训练采样中心 78.81 mm，首帧保护在策略发出动作前结束本次回合。

2026-11-30 实机静止，120/120 个 50 ms 周期同时收到健康的机械臂和夹爪回包。单周期查询耗时 P95 为 16.53 ms，最大 22.58 ms，两设备查询中点时间差 P95 为 8.56 ms。回包时间是主机查询窗口，不是设备共同采样时刻。读回为 Base / Grip_plus，碰撞保护已启用。测量时在夹爪标定高位，非策略观察位。[实机遥测](../outputs/validation/realman_ppo_deployment/onsite_telemetry_20261130.json)

同一检查点的现场历史录像回放使用相同 RGB-D 检测器。俯视录像 20/20 帧有检测，但完整批次最大离散 11.28 mm，末五帧降至 0.41 mm。俯视 TCP 距训练观察位 0.042 mm。稳定对齐批次末五帧离散 0.27 mm，TCP 距训练观察位 18.89 mm，因此可核对视觉输入而不用于策略交接。原录像缺少同步米制夹距和执行参考。[俯视样本报告](../outputs/validation/realman_ppo_deployment/onsite_grasp_flat_observation_20261127_deployment_preflight.json) · [稳定对齐样本报告](../outputs/validation/realman_ppo_deployment/onsite_grasp_aligned_stable_20261127_deployment_preflight.json)

离线用真实部署检查点逐周期对照 MuJoCo。1,087 个周期的 29 维观测、四路 PPO 原始动作和夹距参考一致。通过相同 IK 接受比例从候选推算的 TCP 参考，最大差为 `1.12e-16 m`。同一回合经人工确认入口和仿真执行层跑完，实际仿真净空为 30.55 mm，物理保持 2.991 秒。定向测试覆盖了确认取消、越界、下发故障、漏周期、错误起始位姿、超范围原始夹距和未配对帧。[同源逐周期对照](../outputs/validation/realman_ppo_deployment/shadow_full_cycle_parity.json) · [PPO 回合联调](../outputs/validation/realman_ppo_deployment/ppo_grasp_end_to_end_sim.json)

```bash
ARM_IP=192.168.1.18
OUT=outputs/validation/realman_ppo_deployment

python -I scripts/diagnostics/check_real_ppo_telemetry.py \
  --ip "$ARM_IP" --arm-timeout-ms 400 --cycles 120 --json "$OUT/telemetry_repeat.json"

python -I scripts/diagnostics/replay_real_ppo_shadow.py \
  --recording outputs/validation/realman_installation/onsite_grasp_flat_observation_20261127.npz \
  --stable-frames 5 --spread-limit-mm 3 --json "$OUT/startup_repeat.json"
```

真实的成对 SI 遥测具备后，给回放追加 `--samples path.jsonl`。每行字段为 `timestamp_s`、`tcp_base_m`、`tcp_velocity_base_m_s`、`gripper_width_m`、`gripper_width_velocity_m_s`、`jaw_reference_m`、`tcp_reference_base_m`、`ik_fraction`。首条样本时间须在录像锁存帧之后，后续按 50 ms 网格。终端的 `--cycle-tolerance-ms` 只用于回放审核，滤波和保持估计使用真实观测时间。报告单独标记视觉帧通过、观察位通过、影子保持估计和真机运动就绪。两个入口均只读。

## 现场夹距与执行条件

现场示教器显示末端供电 24 V，开口读数 1001。使用末端 485 默认模式和内置夹爪。SDK 位置接口接受原始位置和等待设置，程序沿用传统现场配置的夹持力回读上限，位置动作速度和力控响应由现场实测确认。[RealMan SDK 位置接口](https://raw.githubusercontent.com/RealManRobot/RM_API2/main/Python/Robotic_Arm/rm_robot_interface.py)

1. 本机闭合曲线使用七个实测净距和六个可配对的 `actpos`。有些位置指令的第一次回读仍是上一条指令的停稳位置。`650` 点的 47.5 mm 净距用于指令换算，回读曲线由相邻实测 `actpos` 插值。[现场采样记录](../outputs/validation/realman_ppo_deployment/field_gripper_evidence_20261130.json)
2. `--gripper-calibration` 使用 `schema_version=1`、`gripper_model="EG2-4C2"`、`source={"type":"field_measurement","record":"实测记录路径"}`。样本包含 `gap_m` 和独立记录的 `feedback_raw` 或 `command_raw`，可以同时提供两项。`samples.opening` 可提供独立的张开样本，也可显式设为 `reuse_closing`。首轮采用后者，沿用闭合时实测的 1–68 mm 区间。[本机夹距标定](../assets/calibration/realman/gripper_gap.onsite_ppo.json)
3. `--site` 沿用传统低位抓取配置，`--observation-site` 提供此前批准的观察位范围，两个范围须相交。现场已有一个覆盖整段的批准范围时，可把原格式的完整配置交给 `--site`。
4. 真机下发延迟、亚毫米参考跟踪和止停仍需在这套执行层上确认。机械臂每次只发一条有界直线，夹爪每次只发有界位置目标。异常时停止向夹爪发出新位置并核对最后一条动作是否停稳。通信异常可能导致软件无法取得止停回执，操作者应能使用现场停止装置。[RealMan 轨迹接口](https://develop.realman-robotics.com/en/robot/apipython/classes/movePlan/) · [轨迹停止接口](https://develop.realman-robotics.com/en/robot/apipython/classes/motionControl/)
