# 部分可观测三物块插入

2026-12-15 在 MuJoCo 中调试。保留 S0～S5、D0～D4、原始接触参数、控制周期、8 秒插入时限和 0.5 秒连续保持验收。下文只描述少量开发轨迹及功能检查，不提供总体成功率或强化学习增益估计。

## 观测边界

- 默认 `initial_only`。预夹持的 TCP 在世界坐标 (306, −39, 876) mm 处获取一次腕部图像。用两套 HSV 阈值和现有的 `UprightCubeDetector` 分别检测蓝色、青绿色侧块，基于 40 mm 边长和顶面深度估计中心与偏航，将正方形的等价方向折回 ±45°。初始任一块缺测即报错，不按真值补齐或重采场景。
- 相机只在编译时添加光学坐标系。使用项目 D435 内参、现有手眼外参和 1 mm 深度量化。D3、D4 原有固定定位偏差和分辨率限制只作用于新测量。保留机械臂、夹爪和插入块的遮挡。原始 XML、物块质量、惯量、接触对及支承带不变。
- 观察后通过原有笛卡尔控制器运动到原插入起点 (350, 0, 844) mm 附近。该段在 reset 内实际推进，单独计入 `approach_s`，不占用原有插入时限。诊断中的 `duration_s` 只计插入阶段，`total_duration_s` 另含初始移位。预夹持稳定和成像的墙钟时间不计入这两项。
- `wrist_hsv` 在插入期间每四步取一帧，左右分开更新。遮挡时保留最近估计和测量时间，`fresh` 只标记本周期的新检测。回正后持续顶住或换侧后推拨停滞，且有一侧视觉已过期时，可主动抬离并回正、移至初始观察位的相同 XY、复拍和返回。复拍时名义插入端高 61 mm，最多在位等待 8 步。整个过程沿用限速、IK 预检和物理时钟，计入 160 步时限，最多尝试一次。遮挡始终存在时沿用已有估计。
- `SlotEstimate` 只从测量、六维力和本体运动推算接触后的几何变化。在推拨阶段检查入口高度和横向载荷，按实际插入端向外位移与估计触壁行程的较小值推进单侧估计。累计推拨会降低可信度。未复拍时不臆测侧块的新偏航角。夹持偏差、侧块转动和滑移都可能带来估计误差。
- 规控、策略、价值网络和名义碰撞预检均不读取实时物块位姿。仿真负责复位、生成传感器数据、奖励、物理成败判定和离线诊断。真实间隙、深度、接触对、剩余边界距离、夹持滑移和隐藏参数都不进入观测。奖励使用真实几何的势差，更新视觉本身得不到奖励。

## 操作与学习

零策略动作保留独立规控。沿用原有对准、倾斜、推拨、力矩修正、退让、换侧和回正下插。当两块都贴近边界时，结合纵横向投影余量和回正可能释放的空间选择推拨侧。长距离推拨后先试插，降低累积误差造成的过推。窄口处名义高度迟迟未进入推拨区时，结合入口高度带内的反复轴向承载触发横拨。回正后用下降响应和载荷判断是否需要再次卸载。

`insertion_v3` 默认以 20 Hz 控制。当前特征 57 维，另有连续 16 帧、每帧 30 维的交互窗口，共 537 维。每帧记录六维力、跟踪误差、夹距、上一动作、伺服接受的平移与转动、实际 TCP 运动、IK 比例和有效标记。回合初始用无效零帧填充。两层一维卷积将历史编码为 48 维特征，再与当前观测拼接交给 PPO。策略的六个输出依次调节横跨通道、沿通道、升降、俯仰、偏航和横向柔顺响应。最后一维的实际位移取决于测得的侧向载荷。所有修正都经过原伺服约束。

`--trace` 按周期保存决策动作、规控动作、学习修正、接受命令及其后测得的力觉和运动。位姿和动作以 m、rad 记录，力与力矩为 N、N·m，间隙和边界字段标有 mm。模型回放另在推拨时观测到的最大横向载荷处计算 `history_sensitivity`。它是策略动作均值对归一化历史信号的雅可比矩阵范数，排除当前帧。非零仅说明局部输入敏感性，不能证明正确识别接触类型或提升成功率。

## 训练与调试

采用 [temporal_2027 的最终权重](../../outputs/insertion/partial/temporal_2027/final) 继续训练，交付 [force_4127 的最终权重和配套配置](../../outputs/insertion/partial/force_4127/final)。根目录的 `outputs/` 按仓库惯例不纳入 Git。另提供[已验证可解压加载的模型包](../../outputs/insertion/partial/insertion_v3_initial_only.zip)。解压后将 `--model` 指向包内的 `model.zip`，保留同目录中的 `config.json` 和 `state.json`。

1. 先用初版模型和少量轨迹排查过推、换侧与边界风险。初版 `contact_2027` 使用早期控制逻辑，未作为交付模型。几何预估不可靠时，144 在刚接触时越界，130238 则在开口已能试插后继续推拨而越界。只按偏航选侧又会让 108 选到边界余量不足的一侧。改为先检查预计回正能否弥补余量损失，长行程时提前试插。
2. 修正规控后从头训练 `temporal_2027`。12 个并行环境，每个环境每次采样 128 步，批量大小 128，学习率 0.0002，初始标准差 0.105，累计 36,864 步。按现有课程从 S5 D1 进入 D4。保留训练时偏采窄缝和旧有越界、掉块、碰撞及超时判据。
3. 观察到 120110 的实测轴向载荷反复升高，但名义底端高度停留在约 40.5 mm，未达到原先的 40.45 mm 推拨门槛，最终超时。增加入口高度带内三次受载触发的低速横拨。纯规控随后可在 5.7 秒完成。沿用上一步模型及优化器，从新回合开始，在 D4 追加 12,288 步，累计 49,152 步、2,140 个优化器步。两个阶段分别记录了[课程采样](../../outputs/insertion/partial/temporal_2027/progress.jsonl)与[D4 追加训练](../../outputs/insertion/partial/force_4127/progress.jsonl)。带探索的训练中仍有越界、超时及一次穿透终止，未放宽判据。
4. 交付模型 SHA-256 为 `6fba4eefbbf0670598b7bf175cbd791927f8b4105d5dacdd01414c5243e6e7c0`。检查点记录了父模型哈希和起始步数。加载时检查场景、手眼标定、观测和动作契约、参数指纹、更新状态及优化器步数。旧 v1/v2 模型保持原文件，不作为 v3 输入。

## 功能诊断

[纯规控记录](../../outputs/insertion/partial/guide_verified.json)与[组合策略记录](../../outputs/insertion/partial/temporal_trace.json)覆盖相同的五条开发轨迹。逐条检查初始几何、视觉读数及隐藏随机参数一致，均仅获取一帧，纯规控的学习修正全程为零。五条轨迹均通过原验收。下表列出组合策略的物理复核数据，时间不含 2.10 秒初始移位。

| 场景 | 初始真实开口 mm | 最终估计 / 真实开口 mm | 最小边界余量 mm | 插入深度 mm | 插入阶段 s |
|---|---:|---:|---:|---:|---:|
| 108 | 18.14 | 21.68 / 22.40 | 0.221 | 38.94 | 5.50 |
| 122 | 16.44 | 21.72 / 22.01 | 1.541 | 39.06 | 5.00 |
| 144 | 14.06 | 21.54 / 22.19 | 0.530 | 39.28 | 5.60 |
| 130238 | 11.13 | 20.86 / 21.82 | 0.305 | 39.35 | 6.15 |
| 120110 | 12.80 | 21.27 / 22.06 | 2.447 | 39.96 | 5.70 |

**力觉支持从触顶转入推拨，时序 PPO 主要提供小幅修正。** 在 [120110 回放](../../outputs/insertion/partial/temporal_120110.gif)和[接触曲线](../../outputs/insertion/partial/contact_120110.png)中，第 30 步进入推拨，第 54 步开始回正。第 32 至 48 步，策略请求的 Z 向修正从约 −0.006 mm/步变为 +0.012 mm/步。第 45 步的动作均值对历史六维力、接受命令和实际运动的局部导数范数分别为 0.0383、0.0172、0.0177。整段轨迹的回放统计与独立加载权重后的逐步记录一致。

五条开发轨迹的单步平移修正模长先在回合内平均、再跨回合平均为 0.0118 mm，数值取自限幅和 IK 之前。主要操作和恢复由规控完成，未观察到需要 PPO 才能解决的案例。没有证据证明策略可靠识别了摩擦、滑移或接触类别。当前优先保留单帧定位和完整规控，策略用于继续研究接触时序。

**间歇视觉作为可选路径。** [122 的腕部视觉回放](../../outputs/insertion/partial/wrist_122.gif)中，规控共取 37 帧，出现一次换侧，在 7.3 秒内完成。该回合没有触发主动移位复拍。主动复拍另在功能测试中注入受阻计数并实际执行抬升、移位、采集与返回，验证时钟和视野恢复。此模式没有单独训练策略。

[物理与视野核验](../../outputs/insertion/partial/physics_verified.json)显示 108 在插入起点左块被遮挡，右块仍可定位。八组极值预夹持保持阶段的单指最小压力为 2.155 N，最大相对平移为 0.0011 mm。双支承带的隔离滑动检查出现方向相反的偏航。所有这些数字均为仿真结果。

## 回归检查

[全仓首轮](../../outputs/insertion/partial/regression.log)运行 643 项，642 项通过。唯一失败项要求评估模块遵守项目的依赖分层。将 PyTorch 求导移入已有的 `rl/common/inference.py` 后，[包结构和命令行检查](../../outputs/insertion/partial/package_tests.log) 10 项和[插入任务检查](../../outputs/insertion/partial/insertion_final_tests.log) 18 项均通过。修复后仅复测这两个范围。

## 后续零样本迁移边界

- 当前几何估计在推拨中会漂移。130238 的最终估计开口比真实值少约 0.96 mm，108 的最小实际边界余量仅约 0.22 mm。不能据此保证实际工位边界。
- 真机需要核对 D435 可见范围和深度缺测、两色 HSV、相机时间同步、手眼外参与桌面参考，确认带预夹持的观察路径。仿真复用了相机标定与深度量化，未模拟所有真实图像噪声。
- 需核对腕部六维力的正方向、力矩参考点、负载与去皮、控制时延、夹爪测量分辨率。当前采用周期末 10 ms 平均读数和初始静载补偿，滤波峰值不代表瞬时冲击。仿真中的微小控制修正可能低于真机可重复执行的尺度。
- 没有连接真机、修改部署流程或开展正式对照、消融和泛化实验。

## 使用与复查

使用仓库 README 的 Python 3.11 环境，安装基础、RL 和视觉依赖。已有结果可直接从 `outputs/insertion/partial` 加载。下列训练命令使用新的空目录，第一段使用当前已含触顶恢复的代码，和开发时分阶段修改规控的过程有差异，不能保证训练权重逐字节复现。第二段使用同一观测模式、历史长度、并行环境数与批量配置，保留优化器，在目标难度从新回合开始。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
OUT=outputs/insertion/partial
MODEL="$OUT/force_4127/final/model.zip"
python -I scripts/diagnostics/validate_insertion.py --uncertainty --json /tmp/physics.json
python -I scripts/evaluate/evaluate_ppo_insertion.py --base --seeds 108 122 144 130238 120110 \
  --trace --workers 2 --json /tmp/guide.json
python -I scripts/evaluate/evaluate_ppo_insertion.py --model "$MODEL" --seeds 108 122 144 130238 120110 \
  --trace --workers 2 --json /tmp/temporal.json
python -I scripts/demos/render_insertion.py --model "$MODEL" --seed 120110 --output /tmp/temporal.gif
python -I scripts/demos/render_insertion.py --base --observation-mode wrist_hsv --seed 122 --output /tmp/wrist.gif
python -m unittest discover -s tests -p 'test_insertion*.py' -v

python -I scripts/train/train_ppo_insertion.py --seed 2027 --uncertainty 4 --timesteps 36864 \
  --n-envs 12 --n-steps 128 --batch-size 128 --run-dir "$OUT/new_curriculum"
python -I scripts/train/train_ppo_insertion.py --seed 4127 --uncertainty 4 --timesteps 12288 \
  --n-envs 12 --n-steps 128 --batch-size 128 --init-model "$OUT/new_curriculum/final/model.zip" \
  --run-dir "$OUT/new_force"
```
