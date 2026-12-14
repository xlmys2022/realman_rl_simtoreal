# 固定 S5 的分区摩擦插入

2026-12-14 在 MuJoCo 中完成。仅使用训练种子 2027。模型和逐回合记录位于 [outputs/insertion/uncertainty](../../outputs/insertion/uncertainty)。开发诊断用于修正控制逻辑，不代表独立成功率。

## 结果与建议

**目前优先用优化后的规控。** 组合控制器能完成大多数随机插入。本轮没有发现残差能稳定补救规控失败的情形，个别轨迹反而因微小扰动错过接触时机。下列各组用途不同，不能用开发集 79/80 和独立集 185/200 相减估计效果。

[交付模型](../../outputs/insertion/uncertainty/contact_2027/final/model.zip)取新版规控下最后一次更新，配套的 config.json 和 state.json 需保留在同一目录。模型 SHA-256 为 `21c6532725639051cad1b811f6e9dc279e952063dbd4205f1d68c2d1d5538110`。本次[训练日志](../../outputs/insertion/uncertainty/contact_2027/progress.jsonl)共 40 次更新、2,880 个优化器步，耗时约 182 s。含探索和课程切换的采样过程中有 496 次成功、78 次超时和 17 次越界。训练中偏采窄缝，不能把采样成功率视为确定性评估结果。

### 组合控制器独立评估

使用预先确定的最终权重，S5、D4、种子 120000～120199。未按这个集合选择模型或调整控制参数。[200 回合记录](../../outputs/insertion/uncertainty/eval_d4.json)同时保存估计间隙、真实间隙、抽样参数与物理核验指标。

| 项目 | 结果 |
|---|---:|
| 全部场景 | 185/200，92.5% |
| 初始投影间隙小于 20 mm | 56/71，78.9% |
| 初始投影间隙至少 20 mm | 129/129 |
| 出现物块间接触 | 77/92 成功 |
| 触发换侧 | 9/15 成功 |
| 成功回合平均深度、平均时间 | 39.21 mm、3.74 s |
| 成功回合最短连续稳定时间 | 0.502 s |
| 成功回合最小边界余量 | 0.0095 mm |
| 全部回合最大滤波腕力、最大接触穿透 | 3.20 N、0.132 mm |
| 每回合平均残差平移模长的均值 | 0.0265 mm/步 |
| 超时、越界、掉块 | 11、4、0 |

所有失败都发生在窄缝。越界包括不足 0.01 mm 的瞬间越界，未放宽判据。部分成功回合的真实余量也远小于模拟定位误差，不能由此推断真机可靠性。

### 哪些接触问题能被解决

- [12 个开发场景复测](../../outputs/insertion/uncertainty/diagnostic_d4.json)逐项核对相同的初始布置与隐藏参数。规控完成 11 个，组合完成 9 个。144 两者均超时，104、122 只在加残差后失败。这些场景是定向诊断，不能估计整体成功率差异。
- 104 的组合控制器有 71 个周期轴向载荷超过 0.35 N，始终没进入拨动状态。122 中规控第 34 步开始换侧，夹持相对位移 0.42 mm。组合控制第 41 步才换侧，此时已滑移 1.07 mm，最终真实开口只到 19.94 mm。144 两者都已把开口扩大到约 21 mm，仍无法及时回正下插。逐步记录保存在 [replays](../../outputs/insertion/uncertainty/replays)。
- 对组合控制的 15 个独立评估失败逐一[复测规控](../../outputs/insertion/uncertainty/failure_followup.json)，规控可以完成 120006、120071、120101。剩余 12 个场景两者都失败。
- 为确认规控失败能否被补救，从种子 130000 起取前 32 个初始真实投影间隙小于 16 mm 的 S5 布置，只按初始几何选择。[规控诊断](../../outputs/insertion/uncertainty/narrow_guide.json)完成 24 个。只对其余 8 个[复测组合策略](../../outputs/insertion/uncertainty/narrow_followup.json)，7 次超时、1 次越界，未救回任何一个。130238 都已达到深度，但 8 s 截止时连续保持分别仅 0.117 s 和 0.259 s。此组和上组都按一方失败筛选，不能用于计算总体增益。

可以观察到的瓶颈是触顶后何时转入推拨、阻力增大时何时卸载，以及换侧之后的重新对准。仅靠现有短时历史和逐步六维残差，未证明学到了可靠的材料辨识或动作切换。进一步探索应优先评估由可测的力、转动响应与开口变化触发的短程恢复动作，并验证真实接触参数与测量误差，再决定是否扩展传感模型。本轮未引入真机执行或相机。

回放包含[组合控制成功 100](../../outputs/insertion/uncertainty/replays/ppo_100.gif)、[规控成功 122](../../outputs/insertion/uncertainty/replays/guide_122.gif)、[组合控制超时 122](../../outputs/insertion/uncertainty/replays/ppo_122.gif)及[共同难例 144](../../outputs/insertion/uncertainty/replays/ppo_144.gif)。4 份 GIF 的回合记录均与对应评估 JSON 一致。画面标注中的真实间隙、深度、边界余量和保持时间是离线信息。

## 场景与课程

保留 RML63II-6FB、EG2-4C2 和三个自由刚体。左右外形各 40 mm 立方，标称间隙 25 mm。插入块沿 X 厚 20 mm、沿 Y 宽 40 mm、高 70 mm，夹指沿宽度方向闭合。桌面有效区 120 × 50 mm，长边沿 X，没有物理墙。S5 初始 XY 和偏航角半幅为 6 mm、3 mm、12°，拒绝初始越界的放置。物块会在接触中自由移动和转动。

| 等级 | 本级增加的因素 |
|---|---|
| D0 | 新控制和观测接口，名义质量、等摩擦双支承带、无夹持或标定偏差 |
| D1 | 左右分别采样 42～94 g，底面平均滑动摩擦系数 0.20～0.56，与插入块的滑动摩擦系数 0.18～0.40 |
| D2 | 预夹持时在指垫切平面内平移 X ±0.45 mm、Z ±0.75 mm，绕闭合轴 Y 转动 ±0.65° |
| D3 | 整回合固定的公共 XY 各 ±0.65 mm、偏航 ±0.5°，叠加每块独立 XY 各 ±0.25 mm、偏航 ±0.4° |
| D4 | 每块底面的两条支承带使用不同材料。保持该块算术平均系数，随机决定高摩擦侧和差值 |

以上区间是工程仿真假设，未经实物标定。侧块按密度 1040 kg/m³ 的 5 mm 壁厚 ABS 外壳和同心均匀内芯建模。壳质量 38.48 g，30 mm 内芯等效密度约 130～2056 kg/m³。令外边长为 a，内边长为 b，壳材料密度为 ρ，单轴惯量为 `[ρ(a⁵−b⁵) + (m−m壳)b²]/6`。覆层质量忽略。夹持块保持实心 ABS，58.24 g。

原底面均匀摩擦时，优化中的规控已在 80 个开发场景完成 77 个。于是把桌面支承改为两条 40 × 8 mm 的边缘带，中心在物块局部 Y = ±16 mm。场景在编译前派生，桌面只使用显式支承对，整块与桌面自动碰撞被排除，其余物体仍与完整盒体碰撞。代理体贯穿盒高以保留倾倒后的桌面支承，模拟的是接触分布，不是覆层的弹性形变。D4 的两条带使用 μ±δ，|δ| 是 `min(μ−0.10, 0.74−μ)` 的 45%～100%。偏心摩擦会改变推拨时的转动趋势。各级都使用同一组支承几何，D0～D3 设置 δ = 0。

## 观测与控制边界

| 用途 | 可用数据 |
|---|---|
| 规控、PPO 和候选预检 | 同一帧侧块位姿估计、本体 TCP、夹距、命令参考和去初始静载的六维腕力。侧块位置和转角向量分辨率分别为 0.1 mm、0.1° |
| 仿真复位与传感器模拟 | 真实材料、惯量、初始夹持偏差和标定误差。只在物理和观测生成中使用 |
| 仿真监督和离线统计 | 真实侧块顶点、夹持相对变换、指垫接触、实际深度、速度、碰撞和穿透。真实余量用于奖励，成功和失败用于终止与奖励 |

策略和价值网络共享 76 维输入。原 36 维加 10 维规控状态与估计边界余量，再拼接前 1、3、7 个周期的六维力、平面误差、高度和间隙。历史不足时用首帧填充。质量、摩擦、真实夹持变换、逐步验收信息和难度均不进入网络。没有从真值生成的置信度。侧块测量由仿真位姿加固定偏差得到，本体和力觉仍较理想，未模拟视觉延迟、遮挡、漂移和逐帧随机噪声。

每周期 50 ms，力觉取末 10 ms 均值。规控按估计余量选择拨动侧，倾斜约 5.4° 让较低边先进入。开口足够后回正，入口受阻时依据轴向力退让，依据扣除 300 mm 名义力臂后的力矩调整水平目标。进展不足、推力大且开口增量小、或预计边界风险较高时，最多执行一次抬离换侧。末端始终保留三个平移和三个旋转自由度。

动作在名义底面中心合成，再把旋转增量折算到 TCP。名义底面距 TCP 44 mm，近桌小残差衰减，满幅平移仍为 1.8、1.8、2.6 mm，绕三轴为 0.014、0.014、0.018 rad。满幅上抬可抵消最大 2 mm 的基础下插。实际执行还受速率、参考滞后、IK、预检和关节限幅约束。TCP 最低参考从 794 mm 调到 792.5 mm。失夹按连续 100 ms 失去双指接触或相对初始夹持平移超过 4 mm 判定。初始真实夹持参考只用于监督。

预检在独立的名义模型内使用候选关节、测得的夹距和侧块位姿，以及名义预夹持变换重建场景。控制路径不复制实际物块自由关节、不调用实际动力学预演、不读取碰撞真值筛选动作。物理推进后检查全程越界和真实碰撞，失败后直接终止，不撤销动作。物理步为 1 ms，8 s 超时。合格插入要求最高底角距桌面不高于 2 mm、倾斜不超过 5°、两侧夹住通道、深度至少 38 mm，并连续稳定保持至少 0.5 s。评估另复核末端两指接触力和全程余量。

## 调试记录

- 早期固定 46 个开发布置，逐步加入动力学、夹持和固定测量偏差，原有引导分别完成 41、39、36 个。主要问题是入口高度切换抖动、触顶后重复下插和高阻力下的指间滑移。
- 分区支承的初版规控完成 77/80。试训使用种子 2027、73,728 步，检查点在 12 个开发场景复测。36,864 步的网络能让 108 避免越界，但使原本能完成的 104 超时。末次更新未解决 108、122、144。旧日志和当时的控制器快照保存在 [pilot](../../outputs/insertion/uncertainty/pilot)，旧控制契约与本次交付模型不同。
- 加入剩余行程预测，避免接近目标时贸然换到更拥挤的一侧。已经开始推开后，若横向力超过 0.38 N 且单步开口增长不足 0.12 mm，可提前卸载并换侧。仅用规控就解决了 108 和 122。最终[规控开发诊断](../../outputs/insertion/uncertainty/guide_d4.json)为 79/80，真实初始间隙小于 20 mm 时完成 32/33。144 换侧后真实通道从 14.06 mm 扩到 21.06 mm，最小边界余量仅 0.207 mm，仍在入口触顶直到超时。
- 规控更新后用同一训练种子从头训练 61,440 步。使用原 SB3 PPO、CPU、12 个环境、128 步采样、128 样本小批、学习率 0.0001，策略和价值网络分别为两层 64 和 128 单元。初始探索标准差降为 0.075。课程固定 S5，从 D1 开始，同一级至少 28 个结束回合且成功率达到 80% 时升级，已开始的回合不变。训练时一半回合优先采样 X 中心距不超过 59 mm 的 S5 布置。独立评估关闭偏采样。奖励保留原进展、力、余量、残差幅度和变化惩罚及终局奖励，不奖励放大残差。

## 物理核验与回归

[物理核验](../../outputs/insertion/uncertainty/physics.json)覆盖 8 组夹持极值组合，每组稳定后再保持 0.5 s，最小单指压力 2.155 N，最大相对平移 0.0011 mm。插入端中心在工具坐标系的最大横向偏差为 0.949 mm，高度偏差为 0.750 mm。横向偏差包括 44 mm 力臂受夹持俯仰的影响。两块采用相反排列的摩擦带，在隔离滑动检查中给定同向 0.07 m/s 初速，50 ms 后偏航分别为 +0.311° 和 −0.311°。任务中没有给侧块施加该初速或额外推力。

[回归日志](../../outputs/insertion/uncertainty/tests.log)记录 14 项插入、10 项包结构、18 项兼容和 16 项运动学测试。8 组极值在标称宽口下都能完成插入。测试还覆盖了接触对是否重复、质量惯量、历史重置、真值越界但测量未越界、预检与实际碰撞隔离。固定测量后篡改质量、摩擦和真实碰撞状态，所选关节目标及接受比例不变。改变测量后，名义预检才会拒绝参考。原版 36 维检查点也通过了[单场景加载回放](../../outputs/insertion/uncertainty/legacy_smoke.json)。未运行全仓库测试。

## 复现

在项目根目录、已安装本项目的 realman_rl 环境中运行。新训练目录需为空。评估时关闭重置缓存，使用保存的难度和确定性动作，检查模型参数、优化器与更新计数不变。初始窄缝按真实侧块沿通道轴投影小于 20 mm 统计。腕力峰值为去静载后各周期末 10 ms 平均力的模长最大值，不表示瞬时冲击峰值。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
OUT=outputs/insertion/uncertainty
MODEL="$OUT/contact_2027/final/model.zip"
python -I scripts/diagnostics/validate_insertion.py --uncertainty --json /tmp/insertion_physics.json
python -I scripts/train/train_ppo_insertion.py --uncertainty 4 --seed 2027 --timesteps 61440 \
  --n-envs 12 --n-steps 128 --batch-size 128 --run-dir outputs/insertion/my_contact_run
python -I scripts/evaluate/evaluate_ppo_insertion.py --base --level 5 \
  --seed-start 100 --episodes 80 --workers 5 --json /tmp/guide_d4.json
python -I scripts/evaluate/evaluate_ppo_insertion.py --model "$MODEL" --level 5 \
  --seeds 108 122 144 100 117 126 168 101 135 104 105 116 --workers 3 --json /tmp/diagnostic_d4.json
python -I scripts/evaluate/evaluate_ppo_insertion.py --model "$MODEL" --level 5 \
  --seed-start 120000 --episodes 200 --workers 8 --json /tmp/eval_d4.json
python -I scripts/evaluate/evaluate_ppo_insertion.py --base --workers 8 \
  --seeds $(cat "$OUT/narrow_seeds.txt") --json /tmp/narrow_guide.json
python -I scripts/evaluate/evaluate_ppo_insertion.py --model "$MODEL" --workers 4 \
  --seeds 130025 130031 130062 130064 130076 130125 130210 130238 --json /tmp/narrow_followup.json
python -I scripts/evaluate/evaluate_ppo_insertion.py --base --workers 6 \
  --seeds 120006 120015 120026 120056 120059 120071 120101 120110 120117 120125 120134 120136 120162 120173 120194 \
  --json /tmp/failure_followup.json
python -I scripts/demos/render_insertion.py --model "$MODEL" --seed 100 --output /tmp/ppo_100.gif
python -I scripts/demos/render_insertion.py --base --seed 122 --output /tmp/guide_122.gif
python -I scripts/demos/render_insertion.py --model "$MODEL" --seed 122 --output /tmp/ppo_122.gif
for p in 'test_insertion*.py' test_package.py test_refactor_contracts.py test_kinematics.py
do
  python -m unittest discover -s tests -p "$p" -v || break
done
```
