# RealMan 分阶段 PPO 真机抓取

在已安装项目和硬件依赖的 `realman_rl` 环境中运行。命令默认使用本仓当前工位的手眼、观察区、抓取区和 EG2-4C2 夹距标定。控制器使用 `Base / Grip_plus`。

```bash
python -I scripts/demos/grasp_real_cube.py ppo --validate-site
python -I scripts/demos/grasp_real_cube.py ppo --ip 192.168.1.18 --plan-observation
python -I scripts/demos/grasp_real_cube.py ppo --ip 192.168.1.18 --execute
```

`--validate-site` 离线加载两个检查点并核对工位。 `--plan-observation` 只读测量当前停点并输出关节路径，无需开启相机。 `--execute` 在现场交互终端执行下面的流程。已在观察位停稳时，程序核对夹距后直接进入视觉预检。

默认 PPO 工位的 XY 圆心为 Base `(334.23, -9.65) mm`，半径 20 mm。视觉定位会核对方块实际位置，执行层将 TCP 目标限制在同一圆盘。实际台面和两个工位配置给出 Z 范围 `[-27.55, 48.00] mm`。终端和运行摘要会显示实测中心和各段目标。[工位几何预检](../../outputs/validation/realman_ppo_deployment/expanded_workspace_geometry.json)

1. **传统规控 → 默认观察位。** 从控制器当前六轴角度规划，支持零位和非零停点。规划器先检查直达关节路径，再尝试经零位或用双向 RRT-Connect 搜索其他路径。规划受控制器关节限位和工位碰撞模型约束。现场核对夹爪为空、路径扫掠区域有净空后输入 `PREPARE_OBSERVATION`，控制器逐段低速执行 MoveJ。观察位为 Base TCP 约 `(316.57, -9.11, 45.96) mm`，程序在这里将夹爪设至约 60 mm。需要调整开口时会提示 `PREPARE_JAW`。传入 `--prepare-site` 可使用额外的启动工作空间限制。 [RealMan MoveJ 和 MoveL 接口](https://develop.realman-robotics.com/en/robot/apipython/classes/movePlan/)
2. **默认观察位 → PPO Reach → 预夹取位。** 程序先在观察位采集 RGB-D，检查并显示预夹取位、夹持位和抬升位，再提示输入 `PPO_GRASP`。确认后重新拍摄并核对方块位置。预夹取位的 XY 取方块视觉中心，Z 为现场夹持 TCP 高度加预夹取净空，当前工位为 `-6.05 mm`。Reach 用独立的三轴 PPO 检查点，保持腕姿和夹爪不动。实测 TCP 距目标须在 1 mm 内，机械臂轨迹须结束且停稳。
3. **预夹取位 → PPO Lift。** 到位后复拍并复查方块偏移、腕姿和夹爪。Lift 从该测量开始运行现有视觉 PPO 检查点。策略请求闭合、夹指接近方块宽度且 TCP 已进入现场夹持位置时，执行层调用 `rm_set_gripper_pick_on` 持续力控夹取。实测夹距、力和力控模式一起确认夹持，在原有策略观测的夹持置信度通道触发抬升。夹持力短暂下降时，暂停发出新的机械臂运动指令并重新累计保持时间。程序采集止停后的相机高度和持续时间证据，现场独立确认实际方块底面离台至少 28 mm 并稳定保持 2 秒后输入 `LIFT_CONFIRMED`。 [训练与仿真验收](realman_ppo_transfer.md) · [RealMan 持续力控抬升示例](https://develop.realman-robotics.com/en/robot/demo/python/lift/)

`--from-zero` 和 `--resume-zero` 可显式核对零位或原零位路径停点。指定自定义工位时，可通过 `--site`、`--observation-site` 和 `--gripper-calibration` 提供各自的现场配置。 `--reach-model` 和 `--lift-model` 可以选用兼容检查点，原 `--model` 参数仍可用于 Lift。

中止后若夹爪仍停在夹持高度并且方块由台面支撑，`--execute --release-at-table` 会预检原位开爪扫掠路径，并在 `PREPARE_JAW` 等待操作员确认。张爪停稳后程序从实测关节角重新规划回观察位。终端在各确认提示前显示正在请求的 SDK 调用及其参数，PPO 闭环使用目标范围和步长，并在日志记录每条实际下发的目标。

## 真机通信与运动保护

- 真机默认按 100 ms 采集和下发，可通过 `--control-period-ms` 在 50–100 ms 内调整。计算下发预算时优先为实机臂爪反馈留出最近的端到端查询时间。臂和夹爪在同一连接上按序读回，运动各自最多保留一个在途目标，反馈缺测时有限补采新数据。SDK 写入回执丢失时进入止停，避免重复下发可能已执行的动作。 [SDK 接收超时](https://develop.realman-robotics.com/en/robot/apipython/classes/roboticArm/)
- 现场 TCP 速度和关节速度使用约 120 ms 的位移窗估计，利用主机收发时间边界和读回量化余量降低误触发。传统 MoveJ 低速读回允许最多 0.5°/s 的小幅偏差，并同时检查 TCP 速度、控制器关节限位和路径偏离。PPO 单周期候选必要时缩短或保持，实际 TCP 越界、偏离在途路径、碰撞防护变化、持续失联等会停止运动。
- 默认 PPO 的每段 MoveL 使用 20 mm XY 圆盘和现场 Z 范围。指定自定义工位时，每段使用所传配置的工作区。执行期间核对关节角、腕姿、工位碰撞和夹距。传统准备阶段独立预检关节路径。现场的临时器具、工件和人员由操作者在确认路径时核对。

## 联调记录

每次运行都会在 `outputs/validation/realman_ppo_deployment/runs/` 创建独立目录。终端开头打印 `summary.json` 的绝对路径。摘要标记当前阶段、模型、到位结果和故障。结束时写入 `trace.jsonl`，包含策略请求、实际反馈、臂爪回执耗时、限幅、缺测、力控闭合及止停结果。在同一工作区联调时可直接读取这些文件。

2026-12-01 的静止遥测收到 120/120 组有效臂爪回包，配对耗时 P95 为 18.6 ms，最大 26.5 ms。从真机非零停点经传统规控到观察位已验收。之后真机 PPO Reach 以 0.90 mm 到位误差、约 59.9 mm 的停稳夹距完成预夹取。低位复拍发现方块中心超出夹持区，随后确认止停。 [只读遥测记录](../../outputs/validation/realman_ppo_deployment/onsite_readonly_latest.json) · [真机 Reach 记录](../../outputs/validation/realman_ppo_deployment/runs/20261201T123753Z-op1s9jmp/summary.json)

2026-12-02 真机从六轴零位通过传统规控到达观察位。该回合随后因 D435 未枚举而中止。相机复连后，另一回合从非零停点经传统规控回到观察位，PPO Reach 以 0.93 mm 误差到达预夹取位，随后 PPO Lift 完成夹持、抬升和保持。止停后 31 帧 RGB-D 的离台距离估计中位数为 34.7 mm，连续 2.00 s 达到 28 mm，夹持力读回为 144 g。操作员确认达标。本回合成功的臂爪配对读回 P95 为 17.7 ms，程序恢复了 101 个单周期反馈缺测。 [零位启动记录](../../outputs/validation/realman_ppo_deployment/runs/20261202T024230Z-bouy37zh/summary.json) · [真机完整回合摘要](../../outputs/validation/realman_ppo_deployment/runs/20261202T032700Z-upcuc7lc/summary.json) · [动作与读回记录](../../outputs/validation/realman_ppo_deployment/runs/20261202T032700Z-upcuc7lc/trace.jsonl)

在原工位范围内的 MuJoCo 分阶段联调中，Reach 给出的预夹取到位误差为 0.71 mm。仿真提高夹持刚度以近似力控闭合后，方块离台 30.8 mm，连续保持 2.99 s。 [分阶段仿真记录](../../outputs/validation/realman_ppo_deployment/staged_simulation.json)

```bash
OUT=outputs/validation/realman_ppo_deployment

python -I scripts/diagnostics/check_real_ppo_telemetry.py \
  --ip 192.168.1.18 --arm-timeout-ms 400 --cycles 120 --json "$OUT/telemetry_repeat.json"

python -I scripts/diagnostics/replay_real_ppo_shadow.py \
  --recording outputs/validation/realman_installation/onsite_grasp_flat_observation_20261127.npz \
  --stable-frames 5 --spread-limit-mm 3 --json "$OUT/startup_repeat.json"
```

现场夹距文件以独立实测的 `command_raw` 和 `feedback_raw` 标定 EG2-4C2。当前张开方向复用实测闭合曲线。 [夹距实测记录](../../outputs/validation/realman_ppo_deployment/field_gripper_evidence_20261130.json) · [夹距标定](../../configs/realman/calibration/gripper_gap.onsite_ppo.json)
