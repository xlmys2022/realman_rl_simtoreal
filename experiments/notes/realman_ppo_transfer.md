# RealMan 纯 PPO 视觉抓取迁移

`realman_transfer` 是固定俯视的 MuJoCo 迁移场景，供训练、评估和离线回放显式选择。它使用实机位姿、D435 安装和夹爪方向。`legacy`、`realman_nominal` 和 `realman_hand_eye` 可继续用于原实验。真机回合沿用同源观测与米制动作，现场终端一次确认后执行。[真机交接与实测要求](realman_ppo_deployment.md)

## 开局定位、随后由 PPO 抓取

`--vision-initial-only` 适用于同一回合内没有外界挪动方块的固定俯视工位。观察位静止后，仿真用一帧对齐 RGB-D 测量方块的 Base 坐标，随后停止策略用相机采集。真机影子接口在第一条本体观测时锁存已配对的有效相机测量，之后每周期接收 TCP、夹距和控制器参考。

- 接触前保持最初的方块坐标。实际夹距、夹距参考和相对位置支持夹持估计后，记录该时刻的 TCP，仅用之后的实测 TCP 位移估算物体中心。夹距明显不再支持夹持估计或本体采样间隔超出配置时限时，要求重新开始并定位。估计不能观察到夹距基本不变的隐蔽滑移。
- 29 个观测通道的维度、顺序和缩放保持一致，位移通道使用首帧或本体推算的中心，年龄通道表示当前估计的新鲜度。逐步日志同时记录相机帧的真实年龄、是否采集了新帧、位置估计来源和有效性。
- PPO 沿用原网络、增量夹爪控制及 `cartesian_task_v10`。每周期的 XYZ 和夹爪动作均由网络给出。IK、FK、关节位置伺服和每 50 ms 合成位移 0.25 mm 的限幅继续由原底层处理。独立的 MuJoCo 物理验收继续核对双侧夹持、物体最低点至少离桌 28 mm，并连续稳定 2 秒。单帧策略在估计条件持续 3 秒后请求结束回合。

本轮从连续视觉微调的 `pure_transfer_seed19607_r5/final/model.zip` 继续训练。继承 1.5 mm 的夹持特征偏移、1.5 mm 的水平死区、1.0 mm 的高度死区、0.8 平滑和 1 mm 满幅位移。由夹持时的 TCP 位移推算抬升时，保持 3 mm 视觉目标中心余量，补偿抓起后实际最低角的净空差。真实几何、原始标定、任务奖励和物理完成门槛均沿用。切换观测契约重新创建价值网络和优化器，保留原臂、夹爪网络以及学习到的夹持门控。训练内评估与独立评估均走完整物理复位。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2
PPO_DIR=outputs/grasp/ppo/tabletop_cartesian/realman_transfer
CONTINUOUS="$PPO_DIR/pure_transfer_seed19607_r5/final/model.zip"
RUN="$PPO_DIR/pure_transfer_initial_reproduction"

python -I scripts/train/train_ppo_tabletop_cartesian.py \
  --scene-profile realman_transfer --stage full --vision-initial-only \
  --vision-lift-margin-m .003 --object-radius .02 --init-model "$CONTINUOUS" \
  --seed 19608 --learning-rate .000001 --reset-exploration --std .007 --jaw-std .014 \
  --n-envs 4 --n-steps 1024 --batch-size 256 --timesteps 16384 --eval-every 4096 \
  --run-dir "$RUN"

tensorboard --logdir "$RUN/sb3"
```

### 单帧策略验收

第一轮正式微调完成 16,384 步和 640 次 Adam 更新。独立评估种子为 506300–506311，目标从半径 20 mm 的圆盘内均匀采样，每回合重新完成观察位的物理复位。首轮末尾检查点在 12 回合中有 12 次通过接近、10 次通过抬升并完成连续稳定保持。成功回合的结束净空为 30.2–30.7 mm，连续物理保持约 2.99 s。回合中累计新增 RGB-D 帧为 0，实际异常碰撞、IK 失败、关节限位和安全中止均为 0。两次失败的物体实际净空分别为 25.57 和 26.25 mm，均在物理审计中判定失败。[独立评估汇总](../../outputs/validation/realman_pure_ppo/initial_holdout_evaluation.json) · [训练摘要](../../outputs/grasp/ppo/tabletop_cartesian/realman_transfer/pure_transfer_seed19608_initial_rgbd/summary.json)

成功回合的 1,007 个控制步使用记录的 29 维观测重新计算，确定性网络的四路输出与执行日志的裁剪前动作最大绝对差为 `2.98e-7`。裁剪后的动作逐项一致，TCP 增量和夹距参考与共用解码器一致。最大合成 TCP 请求为 5 mm/s。四批全量回归共通过 577 项，包括原策略类、奖励、连续视觉完成判据的冻结检查，以及单帧在仿真和影子接口上的逐位观测对照。[逐步动作复算](../../outputs/validation/realman_pure_ppo/initial_actor_action_audit.json) · [全量回归](../../outputs/validation/realman_pure_ppo/initial_full_regression_summary.json)

```bash
MODEL="$PPO_DIR/pure_transfer_seed19608_initial_rgbd/final/model.zip"
OUT=outputs/validation/realman_pure_ppo

python -I scripts/evaluate/evaluate_ppo_tabletop_cartesian.py \
  --model "$MODEL" --object-radius .02 --seed-start 506300 --episodes 12 \
  --compact --json "$OUT/initial_holdout_repeat.json"

python -I scripts/demos/render_ppo_tabletop_cartesian.py \
  --model "$MODEL" --object-radius .02 --seed 506300 \
  --output "$OUT/initial_rgbd_pick_506300_repeat.gif"
```

评估器会先写完整 JSON，再在任一回合失败时返回非零状态。逐步记录可将 `--compact` 换成 `--metrics`。

### 夹持高度再微调

`step_00008192` 检查点恢复了前两次失败，但换一批位置后有三次出现同类问题。物体仍有双侧接触，开口读数仍支持夹持估计，实际物体相对 TCP 下滑而达不到最低净空。将原策略的夹持特征高度从 1.5 mm 调至 0.5 mm 后，三个失败位置和三个已通过位置均完成了重新评估。该参数给已有视觉输入特征提供下降参考，不改变法兰、TCP、桌面或物体几何。[8,192 步检查点评估](../../outputs/validation/realman_pure_ppo/initial_selected_holdout_evaluation.json) · [失效回合的逐步诊断](../../outputs/validation/realman_pure_ppo/initial_fail_baseline_506302.json)

继续用原网络和奖励做 8,192 步微调，以 `5e-7` 学习率在新的抓取深度附近更新，并重新建立优化器。继承上次的 3 mm 中心余量、20 mm 横向随机范围和原物理验收条件。

```bash
PARENT="$PPO_DIR/pure_transfer_seed19608_initial_rgbd/checkpoints/step_00008192/model.zip"
CONTACT="$PPO_DIR/pure_transfer_initial_contact_reproduction"

python -I scripts/train/train_ppo_tabletop_cartesian.py \
  --scene-profile realman_transfer --stage full --vision-initial-only \
  --visual-grasp-offset-m .0005 --object-radius .02 --init-model "$PARENT" \
  --seed 19609 --learning-rate .0000005 --reset-exploration --std .007 --jaw-std .014 \
  --n-envs 4 --n-steps 1024 --batch-size 256 --timesteps 8192 --eval-every 4096 \
  --run-dir "$CONTACT"

tensorboard --logdir "$CONTACT/sb3"
```

### 交付检查点

选用夹持微调的 `step_00008192`。本轮完成 8,192 步、320 次 Adam 更新，臂和夹爪分支均有参数更新。使用从未用于调参的种子 707600–707615，半径 20 mm 随机目标，逐回合完整物理复位。15/16 通过接近，14/16 完成夹取、抬升和稳定保持。成功回合结束时，方块最低点净空为 30.33–30.67 mm，连续保持 2.991–2.992 秒。16 回合策略启动后共采集 0 帧 RGB-D。未观察到实际异常碰撞、IK 求解失败或关节限位触发，路径预检仍拒绝了部分请求。[受测模型](../../outputs/grasp/ppo/tabletop_cartesian/realman_transfer/pure_transfer_seed19609_initial_rgbd_contact/checkpoints/step_00008192/model.zip) · [训练摘要](../../outputs/grasp/ppo/tabletop_cartesian/realman_transfer/pure_transfer_seed19609_initial_rgbd_contact/summary.json) · [盲测逐回合结果](../../outputs/validation/realman_pure_ppo/initial_contact_holdout_evaluation.json)

种子 707608 在夹爪联动约束误差超过 0.001 rad 时触发停止。种子 707614 的 TCP 与夹爪估计给出完成，独立物理审计测到的净空仅 24.90 mm，因此记为失败。两例保留在汇总中。遮挡后的本体推算无法直接识别夹距几乎不变的方块滑移，真机抬升由现场操作员独立核对。

对该检查点的 1,012 步成功回合，逐步重算四个 PPO 输出，裁剪前最大绝对误差为 `2.98e-7`，裁剪后的动作与执行记录完全一致。种子 707612 的方块起点距采样中心 19.0 mm，回放结束时通过了独立的物理验收。[动作复算记录](../../outputs/validation/realman_pure_ppo/initial_contact_actor_audit.json) · [MuJoCo 回放](../../outputs/validation/realman_pure_ppo/initial_contact_pick_707612.gif)

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2
MODEL=outputs/grasp/ppo/tabletop_cartesian/realman_transfer/pure_transfer_seed19609_initial_rgbd_contact/checkpoints/step_00008192/model.zip
OUT=outputs/validation/realman_pure_ppo

python -I scripts/evaluate/evaluate_ppo_tabletop_cartesian.py \
  --model "$MODEL" --object-radius .02 --seed-start 707600 --episodes 16 \
  --compact --json "$OUT/initial_contact_holdout_repeat.json"

python -I scripts/demos/render_ppo_tabletop_cartesian.py \
  --model "$MODEL" --object-radius .02 --seed 707612 \
  --output "$OUT/initial_contact_pick_707612_repeat.gif"
```

## 原视觉策略的连续相机对照

迁移起点是旧场景已完成视觉抓取的 `vision_transfer_step768/model.zip`。沿用 `VisualReachGraspPPOPolicy`、原臂和夹爪分支、29 维 RGB-D 与本体观测、4 维增量动作和 `cartesian_task_v10` 奖励。每个控制周期的 XYZ 和夹爪动作均来自原网络输出。底层将动作解码为米制请求，再执行限幅、平滑、IK、关节控制和安全检查。固定俯视观察位的复位动作由原启动流程执行，随后由 PPO 接管整个抓取回合。

- **场景原点。** `--rebase-visual-inputs` 按两场景名义方块中心在各自 Base 系中的差值，一次移植旧网络的观察锚点和夹爪输入层偏置。此处差值为 `[-65.77, -9.65, -40.00]` mm。每周期仍用当前 RGB-D 估计和机器人本体量生成观测。
- **低位视觉。** `--vision-estimator near_faces` 为仿真和影子接口启用同一近侧面识别，沿观测到的上表面法向补偿倾斜。真实录像的低位跨姿态 XY 偏移由 3.84 mm 降至 1.56 mm。仿真中夹持后拟合法向的 Z 分量曾降至 0.94。过早回到水平估计使视觉 Y、Z 跳变约 2 mm，现将倾斜补偿保留至法向 Z 分量 0.90。原视觉特征中的夹持高度偏移从 3 mm 调至 1.5 mm，适应迁移装配的低位观测。`--vision-lift-margin-m .0015` 给首次 RGB-D 确定的目标中心增加 1.5 mm 上行余量，应对倾斜时方块最低角的高度变化。独立物理验收仍要求双侧夹持、至少 28 mm 净空、连续稳定保持 2 秒。
- **控制增益。** 每个 50 ms 周期的合成 XYZ 请求限幅保持 0.25 mm。原平滑系数 0.3 在该限幅下只提供 1.5 mm/s 的名义参考速度，冻结策略下曾在到达目标前收窄夹爪。训练设置使用 0.8 平滑，并将限幅前满幅位移从 3 mm 调至 1 mm，使近目标未限幅增益为 0.8 mm，接近旧场景的 0.9 mm。夹爪仍用每满幅动作 1.5 mm 的增量尺度。
- **PPO 微调。** 使用半径 20 mm 的随机目标圆盘和完整任务。保留旧网络动作层、夹爪头和原可学习夹持门控，沿用固定 SI 归一化。切换视觉契约时重新初始化价值网络，新建优化器和学习率调度。初次微调的近似 KL 超过停止阈值，在下一轮将学习率从 `1e-5` 降至 `1.5e-6`，并将探索标准差设为 XYZ 0.012、夹爪 0.025。种子 `340000` 用于训练过程检查，独立测试需另取种子。

```bash
MODEL=outputs/grasp/ppo/tabletop_cartesian/rml63ii_6fb/vision_transfer_step768/model.zip
RUN=outputs/grasp/ppo/tabletop_cartesian/realman_transfer/pure_transfer_reproduction

MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2 \
  python -I scripts/train/train_ppo_tabletop_cartesian.py \
  --scene-profile realman_transfer --stage full --object-radius .02 \
  --vision-estimator near_faces --vision-lift-margin-m .0015 \
  --cartesian-smoothing .8 --action-scale .001 --visual-grasp-offset-m .0015 \
  --init-model "$MODEL" --rebase-visual-inputs --reset-exploration \
  --std .012 --jaw-std .025 --learning-rate .0000015 --seed 19606 \
  --cache-startup --n-envs 4 --n-steps 512 --batch-size 256 \
  --timesteps 8192 --eval-every 4096 --run-dir "$RUN"

tensorboard --logdir "$RUN/sb3"
```

连续视觉的第一轮独立评估使用 4,096 步检查点，8 回合通过 1 次。增大原视觉特征的死区并继续微调后，同组位置通过 3 次。固定物体的视觉中心抖动曾反复重置保持计时，有一回合实际已稳定超过 7 秒，视觉计时仍未完成。开局单帧方案消除了这一路持续视觉噪声，代价是抓取后只剩基于本体的物体位置推算。[连续视觉初次评估](../../outputs/validation/realman_pure_ppo/r4_independent_evaluation.json) · [连续视觉复测和诊断](../../outputs/validation/realman_pure_ppo/diagnose_baseline_401200.json)

## 场景依据

- 使用控制器已核对的 RML63II-6FB 运动学、256 mm `Grip_plus` TCP 和 108.469765 mm 名义连接件。MuJoCo 世界系与 Base 的轴平行，Base 在世界 Z 0.790 m，桌面在世界 Z 0.750 m。在 Base 中桌面为 −40 mm，静止 20 mm 方块的几何中心为 −30 mm。[安装与 FK 验证](realman_installation.md)
- 旧 MuJoCo 夹爪沿 TCP X 闭合。现场 RGB-D 对两侧夹指回投，测得闭合轴与 `Grip_plus` Y 的夹角在 1.49° 内。迁移场景把夹爪子树绕法兰 Z 转 90°，同时反转 `grasp_site` 的局部旋转，保留 TCP 原点和姿态。整套夹指、碰撞几何和关节随装配旋转。[夹指方向记录](../../outputs/validation/realman_installation/onsite_grasp_jaw_axis_20261127.json)
- 固定观察位的 Base TCP 约为 `(316.57, −9.11, 45.96) mm`，取自已配对的俯视录像。MuJoCo 用 FK 反解出的等效关节角启动，手腕保持该姿态。默认方块 XY 约为 `(334.23, −9.65) mm`，来自同一高位批次。这个中心的 10 mm 和 20 mm 边界各有 24/24 个采样点可见，30 mm 边界为 20/24，50 mm 边界为 16/24。因此该场景支持 `--object-radius` 至 20 mm，超界配置在创建物理环境前报错。[现场观察位记录](../../outputs/validation/realman_installation/onsite_grasp_flat_observation_20261127.npz) · [启动视野扫描](../../outputs/validation/realman_transfer/sim_visibility_probe.json)
- 手眼读取最新 `calibration.20261127.json`。渲染相机使用 `T_flange_tcp @ T_tcp_color`，OpenCV 光学轴转到 MuJoCo 时翻转 Y、Z。真机回放对重建的相机位姿左乘 `base_leveling`，该项校正基座水平基准，渲染装配只使用物理手眼变换。实机 HSV、640×480 D435 内参及顶面估计器统一。仿真每 50 ms 一次控制，平均每秒 15 次视觉更新，深度取 1 mm 分辨率。现场序列平均 14.50–14.60 Hz。深度噪声、对齐边缘缺测和曝光变化仍由真实数据验证。[现场标定](../../configs/realman/calibration/calibration.20261127.json) · [配对回放](../../outputs/validation/realman_transfer/rgbd_comparison.json)
- 张满实测夹指净距 71 mm，原 CAD 机构的名义上限 66.217 mm。仿真继续使用已验证的关节行程、安全边距及 60 mm 初始夹距。反馈 999/1001（张满）、−2（空夹）以及 241/264（持物）随状态存档。台上夹持的两次力反馈为 140 g 与 787 g，缺少全行程米制映射、夹爪动态和摩擦测量。控制器工具配置为 0.906 kg、法兰系质心 `(10, 44, 204) mm`，模拟附件保留总计 0.1052992 kg 的既有惯性模型。仿真方块名义质量 10 g，实物质量待称。该差异限制对速度跟踪、滑移和持物能力的外推。[现场夹爪回读](realman_visual_grasp.md) · [附件惯性核对](../../outputs/validation/realman_installation/geometry.json)

## 统一策略接口

`VisualPolicyProprioception` 的坐标都以 Base 表达，时间用与相机同域的主机单调时间，夹距、速度和位置用 SI 单位。仿真和影子接口共用 `advance_visual_observation`，结合 `RgbdFrame` 跟踪值编码 `float32[29]`。字段顺序沿用视觉 PPO，依次是 TCP 位置和速度、方块相对 TCP 和目标相对方块的位移、方块速度和表面法向、夹距与速度及开口参考、视觉夹持置信度与检测置信度、测量年龄、视觉保持进度、TCP 参考跟踪误差及 IK 接受比例。抬升目标由首次有效视觉测量建立。仿真真值用于物理审计和既有奖励计算。视觉过期时仿真终止回合，影子接口拒绝继续生成观测。[共用代码](../../src/realman_rl_simtoreal/tasks/grasp/tabletop_policy_io.py)

动作是 `float32[4]`、值域 `[-1, 1]`。前三项是相对上一周期 TCP 参考的 Base XYZ 增量，第四项是配置指定的绝对开口或相对上一开口参考的增量。两种模式均使用既有的米制夹距归一化尺度。迁移档限制 XYZ 合成请求位移为每 50 ms 最多 0.25 mm，对应 5 mm/s 的现场分段保护上限。仿真仍按原平滑、IK、关节限位和碰撞预检执行。设备的 20 Hz 跟踪能力及实时执行时序有待独立验收。[动作接口与尺度](../../src/realman_rl_simtoreal/tasks/grasp/tabletop_policy_io.py)

真实帧可由已验证的 `RealCubeLocalizer` 提供。回放使用原始彩色、米制对齐深度、内参及同时段法兰位姿。

```python
from realman_rl_simtoreal.deployment.policy_io import RealVisualPolicyIO
from realman_rl_simtoreal.tasks.grasp.tabletop_cartesian import CartesianTabletopConfig

config = CartesianTabletopConfig(scene_profile='realman_transfer', jaw_control='delta')
interface = RealVisualPolicyIO(config)
interface.ingest_frame(localized.sample.to_frame(localized.T_base_color))
policy_input = interface.observation(proprioception)
request = interface.decode_action(policy_output, proprioception.jaw_reference_m)
```

示例中的 `localized` 是已配对的实际定位结果，`proprioception` 是同域、完整的本体实测和控制器参考。现有录像可回放视觉通道，仍缺米制夹距连续值、夹距速度、开口参考、连续控制所需的 TCP 参考、IK 接受比例及同步动态 TCP 速度，因此无法构成真实策略输入。`request` 仅包含数据。现场 `grasp_real_cube.py` 的运动授权、净空和保护另有验收流程。[影子接口](../../src/realman_rl_simtoreal/deployment/policy_io.py) · [传统控制现场流程](realman_visual_grasp.md)

## 配对回放

在项目根目录使用 `realman_rl` 环境。输出路径应取新文件。

```bash
LIVE=outputs/validation/realman_installation
MUJOCO_GL=egl python -I scripts/diagnostics/validate_realman_transfer.py \
  --recording "$LIVE/onsite_grasp_aligned_stable_20261127.npz" \
  --recording "$LIVE/onsite_pregrasp_low_rgbd_20261127.npz" \
  --recording "$LIVE/onsite_descend_low_rgbd_20261127.npz" \
  --reference-xy-m .329164 -.021707 \
  --json outputs/validation/realman_transfer/rgbd_comparison_repeat.json
```

配对渲染使用真机预抓取时的无遮挡视觉 XY 作为静止方块参考，比较时只切换仿真夹爪装配。三组真机中心检测分别为 20/20、16/16、15/16，Z 中值比几何中心高 1.88、1.04、1.61 mm。旧装配在两个低位均无法定位，新装配三个位姿均可检测。下降样本相对预抓取的 Y 偏移约 −3.77 mm，仿真偏移约 −4.06 mm。现场已确认方块在下降时保持静止。低位有检测结果时仍可能有遮挡偏差，几何及视觉通过标准继续独立检查。[配对回放报告](../../outputs/validation/realman_transfer/rgbd_comparison.json)

## 迁移准备阶段的冻结对照和短程训练

冻结评估使用旧模型原始权重和特征配置。跨场景评估记录动作限幅及视觉契约变化。微调新建优化器和学习率调度，保留兼容动作头与既有固定归一化，无运行均值或方差可继承。入口按视觉契约变化重置价值网络，从零分支按现有 PPO 初始化。

```bash
MODEL=outputs/grasp/ppo/tabletop_cartesian/rml63ii_6fb/vision_transfer_step768/model.zip
RUN=outputs/validation/realman_transfer/repeat

MUJOCO_GL=egl python -I scripts/evaluate/evaluate_ppo_tabletop_cartesian.py \
  --model "$MODEL" --scene-profile realman_transfer --episodes 1 \
  --seed-start 997100 --compact --json "${RUN}_frozen.json"

MUJOCO_GL=egl python -I scripts/train/train_ppo_tabletop_cartesian.py \
  --scene-profile realman_transfer --stage full --init-model "$MODEL" \
  --n-envs 1 --n-steps 16 --batch-size 16 --timesteps 16 --max-steps 16 \
  --eval-every 16 --cache-startup --run-dir "${RUN}_finetune"

MUJOCO_GL=egl python -I scripts/train/train_ppo_tabletop_cartesian.py \
  --scene-profile realman_transfer --stage full --jaw-control delta --jaw-delta-scale .0015 \
  --n-envs 1 --n-steps 16 --batch-size 16 --timesteps 16 --max-steps 16 \
  --eval-every 16 --cache-startup --run-dir "${RUN}_scratch"

tensorboard --logdir outputs/validation/realman_transfer
```

传统控制用已知仿真目标检查接触和抬升。按现场夹持 TCP 高度下降后形成双侧夹持，TCP 上移约 10 mm，方块上移 8.39 mm，稳定承托力为 0 N。该试验确认名义接触路径可执行，也提供约 1.6 mm 的相对位移记录。[仿真传统控制验证](../../outputs/validation/realman_transfer/classical_grasp_probe.json)

冻结旧权重使用种子 997100，旧场景为 1/1，迁移场景为 0/1。迁移场景在第 828 步因视觉过期终止，失去检测的步占 2.05%，Reach、Lift 均未通过，碰撞率和 IK 失败率为 0。停止时 TCP Z 约为 −9.62 mm，夹距已接近 2 mm，方块仍在桌面上。固定该仿真位姿和方块位置，2 mm 夹距无法检测，60 mm 时恢复，确认了过早收窄对可见性的影响。[旧场景冻结对照](../../outputs/validation/realman_transfer/frozen_legacy_step768_seed997100.json) · [迁移场景冻结评估](../../outputs/validation/realman_transfer/frozen_step768_seed997100.json) · [末段状态](../../outputs/validation/realman_transfer/frozen_failure_trace.json) · [夹距对照](../../outputs/validation/realman_transfer/sim_visibility_probe.json)

从零和微调各完成 16 步、1 次优化器更新，保存的 checkpoint 重新加载后通过契约校验。短程训练只验收模型、采样、更新和保存流程。示例的 16 步回合用于快速验收，正式实验应使用完整回合步数。[从零冒烟](../../outputs/validation/realman_transfer/smoke_scratch/summary.json) · [微调冒烟](../../outputs/validation/realman_transfer/smoke_finetune/summary.json)

最终离线全量回归按测试模块并行执行，573 项通过。测试覆盖历史控制与完成契约、坐标与工具装配、RGB-D 过期、原始夹爪量拒绝、采样范围及两端相同输入的逐位一致性。[回归日志](../../outputs/validation/realman_transfer/full_regression.log)

```bash
MUJOCO_GL=egl python -I scripts/demos/move_to_observation_pose.py \
  --scene-profile realman_transfer --json "${RUN}_setup.json" --output "${RUN}_setup.gif"
MUJOCO_GL=egl python -I -m unittest discover -s tests
```

下一阶段需要成对记录分段 TCP 指令与时间同步回读、测量夹指全行程米制开口和延迟，以及在低位记录闭合后和持物抬升时的可见性。第五关节曾有现场可见晃动，缺少幅度和频谱测量，仍作为机械误差来源记录。附件各部件称重和惯性测量可用于后续补齐动力学。
