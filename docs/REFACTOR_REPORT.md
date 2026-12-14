# 工程重构报告

## 2026-12-14 源码目录合并

`src/realman_rl_simtoreal` 的一级子包由 14 个归并为 8 个。训练、评估、演示和部署仍使用原有命令。下表供直接导入项目模块的外部脚本迁移，路径均相对于 `realman_rl_simtoreal`。

| 原位置 | 当前位置 |
| --- | --- |
| `robot/*.py`、`control/`、`perception/` | `robot/model/`、`robot/control/`、`robot/perception/` |
| `vendor/` | `hardware/vendor/` |
| `paths.py`、`utils/`、`monitoring/` | `common/paths.py`、`common/`、`common/monitoring/` |
| `apps/real_grasp.py`、`deployment/` | `apps/deployment/main.py`、`apps/deployment/` |
| `envs/factory.py` | `tasks/factory.py` |
| `envs/reach/{reach_env,sequence_reach_env,wrappers}.py` | `tasks/reach/{env,sequence_env,wrappers}.py` |
| `envs/grasp/{tabletop_cartesian_env,tabletop_cartesian_vision_env,grasp_lift_env}.py` | `tasks/grasp/{env,vision_env,lift_env}.py` |
| `tasks/grasp/{tabletop_cartesian,tabletop_cartesian_reward,tabletop_policy_io}.py` | `tasks/grasp/{config,reward,policy_io}.py` |
| `envs/insertion/insertion_env.py` | `tasks/insertion/env.py` |
| `evaluation/tabletop_cartesian.py` | `evaluation/grasp.py` |
| `rl/{ppo,ppo_cartesian,ppo_insertion}.py` | `rl/algorithms/{ppo_reach,ppo_grasp,ppo_insertion}.py` |
| `rl/{cartesian_policy,cartesian_reach_policy,vision_policy,ppo_tabletop}.py` | `rl/policies/{cartesian,reach_grasp,vision,joint}.py` |

原有 PPO 加载入口和 SB3 策略序列化路径仍可用。部署程序同时识别新旧两种 `REALMAN_SDK_OBSERVER` 路径。生成新训练记录时，源码摘要使用迁移后的文件位置。已有检查点和历史记录保持原样。

### 离线验证

- 在 `realman_rl` 环境中按文件运行全部 633 项测试。另用两个仿真环境做了 16 步插入训练，重新加载新检查点并完成独立回放。
- 对本地 2,528 份 SB3 模型和 3 份 BC 权重做 CPU 加载与固定输入推理。原可加载的 2,519 份文件摘要、参数和动作与重构前一致。另有 12 份几何视觉 PPO 此前缺少策略类，恢复后分别以两批原始源码快照验证，每份 64 组观测的确定性动作一致。
- 使用各任务原有加载入口核对配置。重构前能通过的 1,560 份全部通过。其余 971 份仍受历史启动姿态、动作或观测契约限制，其中包含上述 12 份旧视觉模型。详细说明见[坐标和检查点](architecture.md#坐标和检查点)。
- 重新保存关节、笛卡尔、Reach 迁移和视觉四种自定义策略的代表模型，用迁移前的代码加载并核对动作，结果一致。
- 固定种子回放对比中，Reach 序列（88000）两次均完成 1 个目标后终止，仅耗时字段有差异。Lift（707612）均在 1,087 步成功，只有源码指纹变化。Insertion（90060、90061，等级 5）两次均成功，结果 JSON 一致。
- 默认工位和两个部署检查点的 `--validate-site` 离线校验结果一致。未连接真机。

## 2026-12-03 历史重构记录

主线为 MuJoCo 视觉 PPO 训练和评估，以及 RealMan 固定观察位 → PPO Reach → 预夹取复拍 → PPO Lift → 实物验收。完整目录和正常入口见 [文件地图](FILE_MAP.md)，模块依赖和仿真控制链路见 [架构](architecture.md)。

### 主要迁移

- **共享几何与控制** 从 `simulation/motion`、`simulation/runtime` 和原硬件配置模块提取 FK/IK、位移请求、观察位、夹爪连杆几何、安装参数以及臂爪反馈定义。分别归入 `control` 和 `robot`。仿真和硬件碰撞预测共用桌面模型装配，仿真执行器与现场静态探针各自持有状态。
- **硬件与部署** 将 `hardware/realman.py` 的 SDK 会话、夹爪驱动拆到 `hardware/sdk.py` 和 `hardware/gripper.py`。将 `ppo_grasp.py` 的节拍、补采、臂爪米制执行、工位检测和止停移入 `hardware`。保留逐条收发和原控制周期，部署通过公开接口组织步骤。`ppo_grasp.py` 从 914 行缩至 264 行。
- **策略与感知** 将原 `ppo_reach.py`、`ppo_shadow.py` 和 `policy_io.py` 合入 `deployment/policies.py`。手眼、相机定位和离线记录读取转入 `perception`，实测夹距码制标定转入 `hardware`。
- **任务与 RL** Reach 观测和笛卡尔状态观测、目标采样、物理保持判据归 `tasks`，Gymnasium 变换包装留在 `envs`。独立推理评估归 `evaluation`，公共 CPU 加载、确定性推理和权重指纹供现有 PPO 路径共用。自定义 SB3 策略类仍在原序列化模块。
- **配置与监控** 将现场 JSON 从 `assets/calibration` 移到 `configs/realman` 和历史档案。默认工位由一份清单选定。原 `ppo_telemetry.py` 和 `ppo_run_log.py` 合入 `monitoring`，闭环事件同时记录策略原始动作、转换请求、实际下发、回执、实测位移、夹距和受限原因。
- **入口与归档** 正式部署入口从 `scripts/demos` 移到 `scripts/deploy`，编排放入 `apps/real_grasp.py`。真机定位、HSV 检查归 `scripts/diagnostics`。BC、旧关节桌面 PPO、局部 GraspLift 课程入口和旧 Reach 诊断归 `experiments/legacy`，历史记录及标定归 `experiments`，仍可用归档入口加载旧权重。删除两个空占位文件 `PPO_GRASP`、`RESUME_ZERO` 和迁移后无功能的旧包入口。

### 控制权和现场限制

Reach 在进入 1 mm 容差后由部署冻结请求，保持腕姿和观察位夹距，等实际停稳才交接。Lift 进入低位对中窗口时，硬件根据策略闭合请求和实测夹距切换到持续力控夹持。该规则会替代位置闭合方式，夹持确认后夹爪由力控保持，短暂失力时暂停新臂运动。这些规则及其触发保护沿用原有执行路径。

PPO 确定性动作、环境奖励及观测动作契约均沿用原实现。执行层把请求换算为米制参考，限制位移或拒绝不通过 IK、现场工作区和碰撞预测的目标。默认现场仍按约 20 mm XY 工位圆盘、既有 Z 限界和 5 mm/s 线速度上限验收。Reach 的 200 mm 半径用于仿真目标采样。现场抓取由止停后的读回、视觉测量和操作员共同验收。 [控制流程与触发条件](realman_ppo_deployment.md)

### 规模

按版本管理范围内的现存文件统计。Python 行数包含空行与注释，训练权重、输出、缓存和 Git 元数据不计。

- 仓库文件数 **321 → 341**。
- `src` 与 `scripts` 共 **163 → 157 个 Python 文件**，**19,581 → 17,870 行**。
- 归档新增 **19 个 Python 文件、2,162 行**。全仓 Python（含测试、归档）由 **207 个、30,181 行** 变为 **219 个、30,659 行**。

### 验收

- `unittest discover -s tests -v` 在 `realman_rl` 的 CPU/EGL 环境通过 **619 项**。原有环境、奖励、物理步进、策略序列化和资源路径回归均通过，另补一项真实驱动与模拟 SDK 的闭环交接测试。
- 重构前后分别加载 5 个现有 PPO 模型。默认 Reach、默认 Lift、连续视觉、旧关节桌面和旧局部 GraspLift 各对照 8 条相同输入。原始与裁剪动作、权重文件 SHA-256 均逐项一致。另对照默认 Reach 的 8 个本体反馈和目标组合，裁剪动作与米制候选逐项一致。
- 默认 Lift 通过种子 `707612` 的现有模型仿真评估。完整回合为 1,087 个 PPO 步，无安全中止。除源文件指纹外，前后评估 JSON 完全一致。
- 现场默认配置和零位路径校验均离线完成。15 份迁移的配置逐字节一致。模拟 SDK 覆盖顺序下发、回执缺失止停和禁止重发，原有离线用例覆盖反馈恢复、预夹取复拍、关节与工位拒绝。
- 常用入口在独立 Python 中检查。仿真训练由现有自动化回归覆盖，保留模型的正常训练入口与加载路径。

### 现场确认事项

此前的手工轨迹指纹脚本依赖旧机器人启动契约，迁移前后的首例都在现用 6FB 的启动校验处停止。脚本和指纹已保留在历史归档，可由原构型和源快照复验。当前主线使用上述 6FB 实际检查点复查。

本次环境为离线仿真及模拟通信。物理抓取状态、现场回包长尾及人工验收留待现有工位的下一次现场联调。
