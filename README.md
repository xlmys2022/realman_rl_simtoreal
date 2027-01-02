# RealMan RL Sim-to-Real

RML63II-6FB、EG2-4C2 和腕部 D435。三个仿真任务共享 MuJoCo 场景加载、运动学和 SB3 PPO。真机提供 Reach → Lift 和预夹持 Insertion 两个入口。后者只运行传统柔顺控制。

## 环境

从仓库根目录在 Linux 的 Python 3.11 环境中运行。已有 `realman_rl` 环境可继续使用。新环境建议先装与本机匹配的 PyTorch 2.14.0 CPU 版，再进行可编辑安装，让脚本直接使用仓库里的配置、模型和场景。

```bash
python -m pip install -e .
# 使用控制器或 D435 时再安装硬件依赖
python -m pip install -e '.[hardware]'
```

相机模拟和 GIF 需要 OpenGL。无桌面环境先执行 `export MUJOCO_GL=egl`。实时窗口另需 Tkinter 和桌面会话。

## 评估与可视化

```bash
python scripts/evaluate.py reach --seed 191000 --episodes 20
python scripts/evaluate.py lift --seed 707600 --episodes 16
python scripts/evaluate.py insertion --base --seeds 108 122 144 130238 120110
python scripts/evaluate.py lift --seed 707600 --render
python scripts/evaluate.py insertion --base --seed 108 --gif outputs/insertion.gif
```

默认从 `models/<任务>/` 加载 `model.zip`、`config.json` 和 `state.json`。只加载可信文件。可通过 `--model` 指向新训练的 ZIP。默认结果只写终端，指定 `--json` 保存汇总，指定 `--trace` 保存逐步 JSONL，输出路径须为新文件。

| 任务 | 正式权重来源 | 任务判定 |
|---|---|---|
| Reach | `random_start_multi_20cm_seed2027_continue` | 随机起点，连续达到五个目标 |
| Lift | `pure_transfer_seed19609_initial_rgbd_contact` 的第 8192 步 | 首帧 RGB-D 和本体反馈，独立核对真实物块的净空、接触和保持时间 |
| Insertion | `force_4127`（旧几何，仅归档） | 初始视觉、力觉历史和接触引导，逐物理步检查推拨行程与稳定插入 |

`insertion_v5` 将侧块活动区域改为软约束，越界仍记录并计入仿真奖励。旧版 `insertion_v4` 将余量不足判为失败，两版成功率不能直接对比。仿真汇总和真机 `localization` 阶段用 `evaluation_version` 标注本次标准。

每个模型目录的 `evaluation.json` 保留当时的最终评估。对照当前 6FB 场景请看同一文件的 `replay_6fb`。历史 Reach 结果与当前场景有逐步差异。

Insertion 现用实测尼龙块几何，旧模型与新环境不兼容。`--base` 不加载模型，直接运行传统控制。仿真按整面支撑的实心块计算惯量，未称重时以 [PA6 参考密度](https://www.ensingerplastics.com/en-gb/shapes/pa6-tecamid-6-natural) 1.14 g/cm³ 估算，插入块 77.1 g，侧块各 90.5 g。摩擦系数仍为仿真假设。默认 `initial_only`。传统模式可加 `--observation-mode wrist_hsv`，正式 PPO 始终使用自身保存的观测模式。用相同种子、`--level` 和 `--uncertainty` 做对照。

## 训练与测试

```bash
python scripts/train.py reach
python scripts/train.py lift --init-model models/lift/model.zip
python scripts/train.py insertion
python -m unittest discover -s tests
```

训练默认值来自 `configs/<任务>.json`，命令行覆盖仅对本次运行生效。Reach 与 Lift 的 `--init-model` 迁移策略权重并重建优化器。未指定初始模型时，Lift 从正式 Reach 迁移臂分支。Insertion 需先在当前几何下重新训练。只有匹配当前场景和控制契约的新模型可续训。

训练按完整 PPO 更新计步，`--steps` 会向上取整到 `n_envs × n_steps` 的整数倍。终端和 CSV 显示最近 100 个已完成回合的成功率、平均回报、任务指标和耗时。每次运行只生成 `outputs/<任务>_<时间>/train.csv` 和 `final/`。需要中途保存时指定 `--checkpoint-every N`，单位为完整更新次数。测试使用临时目录，不会覆盖正式模型。

## 现场检查与部署

### 预夹持 Insertion

**2026-12-28**　按当前工位两次竖直触地读数修正几何。闭爪最低点与 `Grip_plus` 重合，空夹闭合触地 Z 为 −39.800 mm，持绿色块触地 Z 为 −9.073 mm，相差 30.727 mm。[原五姿态报告](real_data/force/20261228T084424Z-3e1t9r1n/summary.json) 的工具系数据已用当前配置离线复算，补偿曲线与噪声结果一致。实际装夹、工具和负载未变，可直接复用。新几何仅做过离线测试。

[现场配置](configs/realman_insertion.json) 使用 Base / Grip_plus、256 mm TCP、桌面 Base Z −39.8 mm 和碰撞等级 4。每回合由初始视觉确定 XY 和 yaw。程序用本机 DH 参数和工具长度计算 TCP 外包络，再从实测关节角逐段检查逆解、关节限位、奇异位形和模型碰撞。外包络内仍可能存在不可达点或未建模障碍。现场须独立确认插入处桌高与配置一致，程序不会用相机读数自动改写桌面保护高度。

**启动与止停**　插入启动不再要求单独的低跟随停止能力验收。默认只读，完整插入仍需有效的测力报告、自动预检和现场交互确认。运行中保留停止请求和独立停稳检查。[2026-12-30 的一次实验](real_data/runs/20261230T083115Z-3axr34mv/summary.json) 在停止请求返回后 1.5 秒内未能确认停稳。离线检查无法验证实际停止距离。现场若无法确认停稳，立即使用现场急停，禁止继续。

**定位验证状态**　2026-12-29 两组存档各 12 帧均能稳定定位，但两次观察中侧块投影到 Base 的 Y 相差约 18～19 mm，桌面孔位也相差约 13～14 mm。两组均未通过活动区域检查。跨视角偏差和绝对位置尚待独立复核，暂只使用不带 `--execute` 的只读预检。单次观测稳定不能证明绝对位置正确。

1. 黄色、深蓝色侧块各 44×44×41 mm。深绿色插入块为 20.5×44×75 mm，短边沿 TCP X，44 mm 边沿夹爪闭合轴。人工居中预夹持，上端抵住基体，底面中心位于 TCP +Z 30.727 mm。实测值约束模型的闭爪指尖和抵靠面。后者距法兰 211.727 mm，仅允许顶面沿法向浅接触基体（模型穿透不超过 0.30 mm）。物块尺寸公差 ±0.5 mm。`clearance_min_size_only_m` 只扣除尺寸公差，未扣定位误差。深度流 848×480 对齐至已标定的 640×480 彩色图。
2. 核对装夹、现场急停、人员和线缆净空、工具及控制器负载设置。夹持须处于模式 6，开度反馈 580～605，力反馈 1650～2150 g。相对本回合初值，开度变化超过 7 或力反馈下降超过 100 g 会中止。仅移动工位可沿用原测力报告。实际装夹几何、工具或负载改变后按[工具说明](tools/README.md#预夹持插入测力)重新测力。以下命令在仓库根目录的 `realman_rl` 环境运行。

```bash
export CONTROLLER_IP=192.168.1.18
export FORCE_REPORT=real_data/force/20261228T084424Z-3e1t9r1n/summary.json
# 离线检查配置、测力报告和指令上限
python -I scripts/deploy.py insertion --validate-site --force-report "$FORCE_REPORT"
# 连接设备，只读预检
python -I scripts/deploy.py insertion --ip "$CONTROLLER_IP" --force-report "$FORCE_REPORT"
```

现场复核定位、装夹、净空及急停后，在交互终端单独启动完整插入。程序会重新预检。提示确认时，回车取消，输入 `INSERT_HELD` 将使机械臂运动。

```bash
python -I scripts/deploy.py insertion --ip "$CONTROLLER_IP" --force-report "$FORCE_REPORT" --execute
```

3. 首次选约 25 mm 净间隙。执行入口会重新取 12 帧，至少 8 帧双侧有效。有效帧不足或离散过大时可输入 `R` 原位重采一次，首批存档保留 `first_` 前缀。查看 `task_yaw_deg`、`gap_m`、`corners_base_m`、起点和扫掠路径，确认现场未变后输入 `INSERT_HELD`。仅初始定位使用 D435。Task 原点在两中心中点下方的桌面上，+X 沿两内表面法向的角平分线，由第一种颜色指向第二种颜色，+Z 朝上。仿真与真机的侧块区域均为 130×60 mm，真机固定在 Task X ±65、Y ±30 mm。估计更新不移动边界。0.5 mm 为建议余量，须核对区域外的实际净空。余量不足会提示或在开口足够时提前试插，单纯越界不会拒绝预检、换向或中止。每块相对初始中心的最大推拨行程仍为 10 mm，真机计入尚未确认的最大可能外移。
4. 确认后复核起始位姿、夹持与控制器保护，按需抬高，转向、平移、下降到达入口，在净空处再次测零。控制器在 Task 中计算插入端偏移和姿态增量，换到 Base 下发绝对 TCP 位姿。全程用 `rm_movep_canfd` 低跟随，周期 100 ms。空程定姿直线、插入的指令巡航上限分别为 10、4 mm/s，实测速度保护分别为 12、5 mm/s。实测速度高于巡航值时按超出量的一半减少后续进给。实测角速度保护仍为 3°/s，接触段转动指令上限仍为 1.5°/s。
5. 目标预留 1 mm，不主动压桌。底面四角净空须在 0～2 mm 内，即估计深度至少 39 mm。最低角净空降至 0.75 mm，或进入 1 mm 内且轴向力达到 0.35 N 时，立即请求止停，后续只回读。若止停后 2 秒内仍未满足稳定插入条件，确认停稳后只能选择延长只读验收或终止，禁止继续下压。规划与发令始终保留 0.75 mm 净空。
6. 夹持、对齐、深度、接触力与静止条件连续满足 0.5 秒后给出初判。`bottom_contact` 表示在 1 mm 内持续测得轻微轴向承载（0.35～1.8 N，不含上限，横向力低于 0.30 N），`near_bottom` 表示达到稳定插入深度但缺少持续接触证据。独立回读确认停稳后保持夹持，人工确认实际插入与滑移，侧块越界单独记录，不影响插入结论。常规间隙通过后再逐步缩小间隙或引入偏航与错位。窄缝的居中终点预检按侧块刚好让出插入宽度计算，实际执行始终按当前估计检查指爪碰撞。

空程纯转向采用五拍起步和末段减速。`approach_angular_speed_deg_s` 目标为 9°/s。`low_follow_stop_verified` 和 `approach_turn_verified` 仅共同控制空程转向提速，不影响插入启动。任一项关闭或缺失时，指令上限仍为 1.5°/s。提速目标按原 0.5 倍系数换算为 4.5°/s，受现有保护限制，提速后指令上限最多 3°/s。`pose_command.turn_command_deg_s` 由转角增量和实际发令间隔计算，段首无间隔时留空。实测速率须用反馈计算。

推拨打开间隙后，保持横向和姿态参考，暂停下压，保留向上退让。实测达到静止条件，且位置、角度跟随误差分别小于 0.35 mm、0.002 rad 后才开始回正。等待记录在 `push_settling`，原超时和保护持续生效。减压直接调整 Z 轴，横向位移和转动仍按平滑后的增量执行。

当前采用工具系局部去偏后的 |Fz| 识别轴向受阻，原始六维力和变换记录保留符号。0.35 N 开始减速，0.8 N 识别边缘承载，1.0 N 不再下压，继续增载至 1.8 N 逐渐增加退让。受阻 1.2 N 且开口滞涨持续 0.4 秒后尝试换向。合力 3 N 或合力矩 0.45 N·m 立即触发止停，独立于普通调节，未滤波的去偏值同时受检。现场未验证载荷符号和测点，禁用力矩微调。

将滤波后的工具系力转到 Task 并沿槽口横向投影。仅在推拨侧底边到达内壁、横向重叠且实测向外移动时估计位移。达到 0.30 N 可直接确认，轻载要求约 0.3 秒内投影同号，幅值均不低于门限的一半，均值幅度达到门限。门限取 0.05 N、五姿态和入口测零的滤波 X 向噪声 P99 中的最大值。只累计接触后的实际行程。日志中的 `push_force_n` 和 `push_delta_mm` 分别记录有符号投影和本次估计增量。侧块移动仍须现场核实。局部卡滞只在推拨侧底边进入内壁且横向重叠时累计，空行程、脱离接触和卸载时清零。

空程只在预检过的定姿直线上允许沿运动方向滞后最多 8 mm，空程横向偏离和超前仍限 1 mm。正式插入（含卸载和换向）的指令领先预算为 0.95 mm（`contact_lead_m`），TCP 跟踪误差硬限独立设为 1.5 mm（`contact_path_error_m`）。角度误差仍限 1°。接近终点自动减速，直线终点位置容差 0.6 mm。接近段行程连续 5 秒无进展或目标发完后 5 秒未停稳，正式插入连续 20 秒深度和开口均未改善超过 0.2 mm，或达到 110 秒任务时限，均请求暂停。

**只有独立验停通过才出现继续选项。** 等待期间保持夹持和安全回读，禁止移动工件或机械臂。确认工位及装夹未变后输入 `C`，程序复核姿态、保护、夹持、力和碰撞条件，从实测停点重建参考，保留原定位、侧块估计、测力零偏及推拨历史。等待不计入任务时间，到达总时限后选择继续可再运行一个时间窗口。输入 `Q`、回车或断开终端均终止。安全故障、通信异常和止停未确认均不可继续。暂停与恢复只经过离线验证。

按当前 100 ms 周期，单次完整回读耗时达到 100 ms 且低于 150 ms 时，仍检查夹持、过载、碰撞和近桌止停，跳过本帧发令并立即重采位姿、力和夹爪。下一帧须在 100 ms 内完成，两帧合计须小于 200 ms。恢复后发令间隔仍至少 100 ms，不补发。日志用 `feedback_overrun` 和 `feedback_recovered` 标记跳帧和恢复，`jaw_latency_s` 记录夹爪查询耗时。

单帧达到 150 ms、重采未及时恢复、SDK 读写失败或安全超限时，运动中立即请求止停。止停确认最多观察 1.5 秒，须连续 150 ms 各关节相对静止起点变化不超过 0.015°，且轨迹状态为 0。每帧均可作为候选起点，逐帧淘汰中途越限的起点。回读中断超过 100 ms 后重新累计静止时间。`stop_check` 记录超限关节、回读间断、相对首帧的关节变化和 TCP 位移、距最后指令的 TCP 误差。轨迹状态为空表示该帧没有查询结果。止停不明时立即使用现场急停。中止后按现场规程恢复到可见两侧顶面的观察位，新回合重新定位。

观察位没有固定的高度或角度。真机逐帧提取 HSV 连通域，比较块中心和附近桌面的深度重建高度。局部高度差须接近 41 mm，容差随深度离散程度取 6～8 mm。顶面深度和亮度辅助分离同色侧壁，邻近高光仅在深度支持下参与补全。轮廓射线与配置的物理顶面（当前 Base Z +1.2 mm）求交，用 `minAreaRect` 拟合并检查边长 ±10% 和至少 80% 填充率。融合时按 XY 和 yaw 检查帧间一致性，视觉重建的绝对 Z 仅作诊断。Task、工位碰撞与近桌止停始终使用配置的桌高。

每次在 `real_data/runs/` 新建目录。只读和执行入口均在初始观察结束时保存已采集的同步帧，定位失败也保留。打开 `observation.png` 和 `hsv.png` 对比首帧原图与分割结果。`observation.npz` 保存整批 `rgb`、`depth_m`、`timestamp`、`camera_to_base`、共用的 `intrinsics` 和 `distortion`，以及按帧、颜色（黄色、深蓝）、行、列排列的 `hsv_masks`。`trace.jsonl` 中的 `vision` 事件按从 0 开始的帧号记录各色像素数、深度筛选、轮廓及判定结果。

`summary.json` 保存配置、观测、阶段、时延、完成时间及结果或错误，`trace.jsonl` 保存回读、透传指令、力、估计间隙、深度和边界余量。`lag_trip` 用 `source` 区分回读超限（`feedback`）与未发送的候选目标（`candidate`）。`speed_trip` 记录超速帧，`side_limit_trip` 记录估计与保守行程，其他回读异常见 `feedback_trip`。用 `state_timestamp_s` 关联同帧反馈，通信失败时仅保存已采集字段。`stop_ack` 表示 [SDK 停止请求](https://develop.realman-robotics.com/robot/apipython/classes/motionControl/) 返回成功。随后 `stop_check` 记录关节变化、持续静止时间和查询到的轨迹状态。只有 `stop_confirmed` 表示通过停稳判定。真机参数与仿真配置分开。按需用 `--profile` 给测力和插入指定同一份现场配置。

### Reach → Lift

三项任务的工具点定义有区别。Reach 仿真跟踪法兰 `ee_site`，真机交接用 `Grip_plus` 的位置误差。Lift 使用独立的桌面场景和实测抓取高度。该旧场景的闭爪指尖在 TCP 上方约 4.44 mm，复用其近桌碰撞预测前应复核夹指净空。Insertion 的 `tip_tcp_m` 仅描述绿色块底面相对 `Grip_plus` 的偏移，不参与 Reach、Lift 或手眼外参计算。

```bash
# 完全离线，校验两个模型、标定、工位、零位到观察位的路径
python scripts/deploy.py --validate-site --from-zero

# 以下命令会连接设备，只读检查。CONTROLLER_IP 使用现场控制器地址
python scripts/check_hardware.py arm --ip "$CONTROLLER_IP"
python scripts/check_hardware.py gripper --ip "$CONTROLLER_IP"
python scripts/check_hardware.py camera --locate --ip "$CONTROLLER_IP"
python scripts/check_hardware.py communication --ip "$CONTROLLER_IP"
python scripts/deploy.py --ip "$CONTROLLER_IP" --plan-observation
python scripts/deploy.py --ip "$CONTROLLER_IP"
```

[工位清单](configs/realman.json) 指定手眼、夹距及两段工作空间。现场重新核对工具、标定、限界、急停和净空后，由现场操作员在交互终端使用 `--execute` 并确认动作。**单独指定 `--prepare-site` 也会在确认后执行观察位准备动作。** `--from-zero` 和 `--resume-zero` 分别核对零位和路径停点。`--release-at-table` 只用于物块已由台面承托的现场恢复。

- 传统路径到观察位，静止定位并核对目标。人工确认后复拍，PPO Reach 在固定腕姿下接近预夹取位。
- 到位后等待停稳，再拍摄 Lift 首帧。低位对中后执行器按标定切换到力控夹持，以回读确认。估计保持结束后，实际成功仍需独立现场确认。
- 工位保留 20 mm 平面半径、速度限制、轨迹及碰撞检查。通信缺测只在时限内补采。动作回执不明时中止并尝试止停，禁止自动重发。出现故障时按现场规程核查设备与夹爪状态。

[实测记录和说明](real_data/README.md) 集中保存标定、力辨识、通信、RGB-D 和运行记录，包含失败记录。真机日志写到 `real_data/runs/`。独立工具见 [tools](tools/README.md)。原始资产、来源及许可见 [机械臂](assets/robots/rml63/SOURCE.md) 和 [夹爪](assets/grippers/eg2_4c2/SOURCE.md)。
