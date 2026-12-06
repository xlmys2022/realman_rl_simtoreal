# RealMan 分阶段 PPO 部署

```bash
python -I scripts/deploy/grasp_real_cube.py ppo --validate-site
python -I scripts/deploy/grasp_real_cube.py ppo --ip "$CONTROLLER_IP" --plan-observation
python -I scripts/deploy/grasp_real_cube.py ppo --ip "$CONTROLLER_IP" --execute
```

`--validate-site` 离线加载两个检查点并核对工位和固定观察位。`--plan-observation` 连控制器读取停点并生成 MoveJ 路径。`--execute` 需要现场交互终端。控制器使用 `Base / Grip_plus`，默认工位见 [配置说明](../configs/README.md)。

## 现场交接

1. **固定观察位。** 从当前停点进行传统路径预检，优先直达，再尝试经零位或双向 RRT-Connect。操作员确认后逐段执行 MoveJ。当前观察位 TCP 为 Base 约 `(316.57, -9.11, 45.96) mm`，夹爪停稳在约 60 mm。观察位由固定预设给出。
2. **动态预夹取位。** 在观察位采集静止 RGB-D 并核对定位时效、深度和方块方向。以方块 Base XY 为目标，预夹取 TCP Z 取现场夹持高度加 20 mm 净空，当前为 `-6.05 mm`。显示三段目标并取得 `PPO_GRASP` 确认后，复拍且限制目标偏移。
3. **PPO Reach。** 三轴网络给出位置增量。腕姿与夹爪保持起始状态，硬件约束 TCP 下界。TCP 进入 1 mm 容差后，既有流程冻结请求并等待轨迹结束、速度降至停稳范围。交接时复拍并核对方块偏移和夹指对中。
4. **PPO Lift。** 使用复拍的首帧和后续实际本体反馈。策略输出 XYZ 与夹距。现场夹取 TCP Z 来自实测 `-26.05 mm`，抬升验收目标由该高度和检查点的 30 mm 抬升设置得到 Base Z `3.95 mm`。两者是预检和回合验收的几何参考。
5. **结果验收。** Lift 估计满足结束条件后，停止发出新动作，复核臂爪是否停稳。程序记录止停后的视觉测量。现场独立确认方块实际离台至少 28 mm 并连续保持 2 s 后，输入 `LIFT_CONFIRMED`。

## 规则与保护

- Reach 到位后的保持与阶段切换来自部署规则。Reach 全段保持观察位夹距，Lift 从低位复拍后的新反馈开始。
- Lift 策略请求闭合、TCP 到达低位对中窗口且实测夹距接近方块投影宽度时，执行器以持续力控夹持替代位置闭合。力控模式、夹距和力一起确认夹持。夹持确认后由力控保持开口，夹持力短暂下降时暂停新臂运动并重新累计保持时间。
- 真机默认控制周期 100 ms，可显式选 50–100 ms。单 SDK 连接中按序查询机械臂、夹爪与轨迹。反馈缺测只在当前预算内补采新数据。无法确认运动指令回执时进入故障止停，发出的动作仍需实测反馈确认。
- 默认现场有效 XY 为 Base `(334.23, -9.65) mm` 周围半径 20 mm 的圆盘，实际 TCP Z 限在 `[-27.55, 48.00] mm`。现场线速上限为 5 mm/s，保护包括读回速度、工作区、关节限位、腕姿、直线路径偏差、碰撞防护等级和静态碰撞预测。MuJoCo Lift 的训练圆盘用于采样方块，Reach 训练目标半径 200 mm；真机实际 TCP 受工位独立约束。
- `--from-zero` 和 `--resume-zero` 核对指定启动停点。`--release-at-table` 是现场原位张爪后重新准备的独立流程，会检查空域并请求确认。传统分段诊断由同一入口的 `survey`、`move`、`open`、`grasp` 子命令提供。

## 运行日志

每次部署在 `outputs/validation/realman_ppo_deployment/runs/` 写入 `summary.json` 和 `trace.jsonl`。摘要记录阶段、配置来源、检查点、结果及延迟分布。明细按阶段与周期记录 PPO 原始动作、Box 裁剪动作、米制候选、实际 SDK 指令和回执、实测臂爪状态、运动增量及限幅、延迟或拒绝原因。反馈时间来自主机单调时钟的查询窗口。下发事件与确认回执独立记录。

停机时可单独用 `scripts/diagnostics/check_realman_communication.py` 做原有 50 ms 主动只读检查。既有真机验收数据见 [历史部署记录](../experiments/notes/realman_ppo_deployment.md)。

## Communication Monitor

在部署所在的 Linux 主机运行查看器。它使用 Python 的 Tkinter，需要可用的桌面显示。选择一个当前用户拥有的私有目录，并在两个终端中使用相同的绝对地址。例如在两个终端设置相同的 `SOCKET`，其中父目录先创建一次。

```bash
install -d -m 700 "$XDG_RUNTIME_DIR/realman-monitor"
SOCKET="$XDG_RUNTIME_DIR/realman-monitor/events.sock"
python -I -m realman_rl_simtoreal.monitoring.communication_monitor --socket "$SOCKET"
```

在部署终端使用同一个 `SOCKET`。以下是带监控的只读路径检查。现场执行仍用既有的 `ppo --execute` 启动方式和人工确认流程。

```bash
SOCKET="$XDG_RUNTIME_DIR/realman-monitor/events.sock"
python -I scripts/deploy/grasp_real_cube.py ppo --ip "$CONTROLLER_IP" \
  --plan-observation --monitor-socket "$SOCKET"
```

`survey`、`move`、`open`、`grasp` 和 `ppo` 均接受 `--monitor-socket`。省略参数时发布器关闭。`--validate-site` 只做原有离线校验。查看器可在部署前或运行中开启，同一路径允许重启后接收新事件，每条实际 SDK 调用仍由部署进程执行。控制线程将事件快照追加到定长队列，队列满时淘汰旧事件。发布线程负责编码和非阻塞本机数据报投递，无法投递的事件就地丢弃并计数。临时目录中的套接字由查看器持有，重启可复用同一路径。

- 状态栏显示 SDK 会话最后观测到的状态与监控新鲜度。近 10 秒的调用和失败率来自收到的 SDK 事件。周期超时率使用现有反馈发布截止判断，反馈缺测另计。监控序号断档、发送丢弃和接收缓冲淘汰可能描述同一条观测缺口。
- 时序图的实线区间来自调用或实测等待的主机单调时间。策略前向只覆盖实际推理调用。PPO Reach 和 Lift 各有自己的周期段，时序图标出的发布截止与下发窗口来自控制器现有预算。传统动作阶段的闭环周期信息显示为未获取。
- 实时曲线以 SDK 应用层耗时为口径，包含主机及控制器处理时间。纯网络延迟未获取。实际控制周期是控制端相邻已发布样本的时间差，包含因控制缺测而跨过的周期。
- SDK 列表的返回码和动作到位各自显示。参数和回包按有界摘要展示。PPO 对比页可切到最新策略请求或最近已有后续读回的周期，反馈、位移、到位判定及现场实物验收分别取自已有数据。

查看器默认每秒刷新 8 次。可用 `--refresh-hz` 在 5～10 Hz 内调整，接收端持续排空本机套接字。界面默认 14 磅，可用 `--font-size 17` 进一步放大。
