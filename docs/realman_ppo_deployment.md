# RealMan 纯 PPO 真机交接

部署源是 `pure_transfer_seed19609_initial_rgbd_contact/checkpoints/step_00008192/model.zip`。实际受测文件的 SHA-256 为 `b6040cdc743306329d552164b8263dac1af57b4ceaa9d2cab64dc4fe9a2d205e`。训练保存的网络、观测字段、动作契约及标定哈希由原加载器核对。影子运行再核对模型参数摘要与已完成的训练步数。默认读取上述本机训练模型。[训练与仿真验收](realman_ppo_transfer.md)

## PPO 抓取入口

`grasp_real_cube.py ppo` 沿用 `Base / Grip_plus`、已验证的相机配对及现场 `MotionLimits` 做交接预检。预抓取验收文件仅用于观察位核对，它的工作空间和批准范围仍以原文件为准。

`execute_ppo_grasp` 是独立的 PPO 回合入口。每回合先读取底层就绪快照，将检查点、时限和现场限值提交人工确认，再由底层复核确认期间状态并采集新鲜的起始帧。每次前进只提交 PPO 给出的 TCP 候选和夹距目标。结束或故障均要求底层停止新动作并维持安全的持物状态。底层负责经现场验收的同步传输、FK/IK、关节和碰撞检查及断连保护。当前命令中 `ppo` 提供只读预检，真机连续执行等待该底层验收。

```bash
SITE=assets/calibration/realman/grasp_site.onsite_pregrasp_20261127.json
python -I scripts/demos/grasp_real_cube.py ppo --site "$SITE" --validate-site
python -I scripts/demos/grasp_real_cube.py ppo --site "$SITE" --ip 192.168.1.18
```

## 每个周期的数据

- 观察位静止、曝光预热后，比对连续的对齐 RGB-D 帧。只锁存经检查的最新帧。视觉使用现有手眼链和 `base_leveling`，本体 TCP、控制器参考及动作保持控制器 Base 坐标。首帧后，仍以本体量更新 29 维观测。
- 每 50 ms 一条同域的本体样本。样本需要实测 TCP、TCP 速度、夹距和夹距速度，以及底层实际接受的 TCP 参考、IK 接受比例和夹爪的连续米制逻辑参考。控制器的原始开口、实测 TCP 和末次位置下发回执分别属于不同字段。影子回放发现周期丢失、时间倒序或夹持估计失效后结束回合。
- 归一化与仿真共用：网络输出 Base XYZ 增量和夹距增量，先按原 Box 裁剪。XYZ 用检查点的 1 mm 满幅尺度，合成请求限于 0.25 mm/周期。夹距增量满幅 1.5 mm，逻辑参考按 2.000–64.217 mm 裁剪，复位参考为 60 mm。逻辑开口参考连续积累，未来底层位置量化命令与逻辑参考分别保留。
- 影子输出保留裁剪前动作、裁剪后动作、米制请求和 IK 前候选位置。候选和仿真共用 0.8 笛卡尔平滑、5 mm 参考滞后和仿真工作空间限幅。真机底层须独立核对现场工作空间、关节约束、固定腕姿及实际 IK 接受比例。软件根据夹距与 TCP 得出的保持完成标记需要独立实物核对。稳定夹距也可能伴随方块滑移。

## 已验收阶段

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

## 现场待补数据

现场示教器截图显示末端 24 V、内置夹爪已打开、开口读数 1001，页面只有松开和闭合。RM_ARM+ 旁的 115200 bps 是该未启用选项的显示值，夹爪原生 RTU 地址、串口参数和模式仍需核对。保留现有内置夹爪配置。[现场夹爪证据](../outputs/validation/realman_ppo_deployment/field_gripper_evidence_20261130.json)

1. 机械臂保持净空高位，空爪，人工在示教器按现场规程移动，每点停稳后记录夹指内侧实测净距和 SDK/示教器的开口回读。闭合和张开方向分别记录，优先覆盖 2、10、20、30、45、60 和 64.2 mm 附近，并让两方向的实测端点包围策略的 2.000–64.217 mm 区间。保存真实测值，近似目标只是取点指引。指令位置量只有经过实发和测量才另外记录。已知张满 71 mm、回读 999/1001，以及夹持 20 mm 方块时的 241/264 是历史独立工作点。
2. `--gripper-calibration` 验证实测净距文件。JSON 字段为 `schema_version=1`、`gripper_model="EG2-4C2"`、`source={"type":"field_measurement","record":"实测记录路径"}`、`samples={"opening":[…],"closing":[…]}`。两个方向的每点包含 `gap_m` 和 `feedback_raw`，有独立指令测量时可附 `command_raw`。每条曲线区间外报错。
3. 连续执行仍需要在现场批准的净空工位实测下发延迟、参考跟踪和断连止停。现有受保护的分段 `rm_movel` 接口会跳过约 1 mm 以内的请求。CANFD 高跟随要求更快的低层更新，须实测所用模式及设备端止停，并保持上层 PPO 50 ms 周期。现有夹爪的位置指令接口缺少单次可核对的限速限力参数。原厂的 EG2-4XX Modbus 协议提供开口、速度、力和停止能力。第三代控制器文档支持末端 RS485 作为 RTU 主站，模式切换可能影响现有夹爪入口，且 Modbus 超时配置最小量级为 100 ms，仍要验证断连和执行时序。独立验收期间须保留碰撞保护、工作空间、限速和人工确认。[RealMan 轨迹接口](https://develop.realman-robotics.com/en/robot/apipython/classes/movePlan/) · [RealMan 夹爪接口](https://aa.realman-robotics.com/en/robot/apic/classes/gripperControl/) · [第三代控制器 Modbus](https://develop.realman-robotics.com/en/robot/apipython/classes/modbusConfig/) · [EG2-4XX 原厂手册](https://en.inspire-robots.com/wp-content/uploads/2024/02/INSPIRE-ROBOTS-ELECTRIC-GRIPPER-USER-MANUAL.pdf)
