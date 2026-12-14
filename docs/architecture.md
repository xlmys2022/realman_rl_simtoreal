# 当前工程架构

## 依赖和职责

| 子包 | 职责 |
| --- | --- |
| `apps` | 组织训练、可视化与部署。`apps/deployment/main.py` 处理现场命令，调用同目录的预检、启动、策略适配和交接模块。 |
| `common` | `paths.py` 定位仓库资源，`artifacts.py` 处理文件和摘要，`monitoring/` 记录诊断时延与运行事件。 |
| `evaluation` | 用固定种子独立回放调用方提供的策略，汇总物理验收结果。 |
| `hardware` | `sdk.py` 串行收发，臂、夹爪和相机驱动负责设备交互。`communication.py` 管理回读节拍与超时，`safety.py` 和 `workcell.py` 检查运动约束，`cartesian_servo.py` 管理在途目标与止停。`vendor/` 提供厂家 FK/IK 对照接口。 |
| `rl` | `algorithms/` 管理 PPO 构建、回调与检查点，`policies/` 定义自定义网络，`common/` 共享 SB3 环境包装、推理、日志和权重指纹。 |
| `robot` | `model/` 定义机构尺寸、安装参数、坐标、观察位和反馈结构。`control/` 提供 FK、IK、位移限幅及路径搜索。`perception/` 读取标定并从 RGB-D 恢复 Base 系方块位姿。 |
| `simulation` | 加载 XML、装配模型、推进动力学、模拟夹爪和 RGB-D，检查接触与执行器限制。桌面静态几何检查也供真机碰撞预测使用。 |
| `tasks` | `reach/`、`grasp/`、`insertion/` 各自包含 Gymnasium 环境、配置、奖励和策略接口。环境维护回合状态并推进仿真。配置和策略编解码可单独导入。 |

## 任务代码位置

| 任务 | 环境 | 策略接口 | PPO | 独立评估 |
| --- | --- | --- | --- | --- |
| Reach | `tasks/reach/env.py`、`sequence_env.py` | `tasks/reach/observation.py` | `rl/algorithms/ppo_reach.py` | `evaluation/reach.py` |
| Grasp | `tasks/grasp/env.py`、`vision_env.py` | `tasks/grasp/policy_io.py` | `rl/algorithms/ppo_grasp.py` | `evaluation/grasp.py` |
| Insertion | `tasks/insertion/env.py` | `tasks/insertion/policy_io.py` | `rl/algorithms/ppo_insertion.py` | `evaluation/insertion.py` |

`tasks/factory.py` 选择单目标或连续 Reach 环境，以及真值或视觉抓取环境。插入任务直接构造 `InsertionEnv`。旧局部夹持环境与奖励分别在 `tasks/grasp/lift_env.py` 和 `tasks/grasp/lift.py`。

核心依赖向下流动。仿真与任务层可以独立导入，硬件闭环接受米制运动请求和碰撞模型。两条执行路径通过任务契约交换策略数据。

```text
训练 / 评估入口 → 应用 → PPO 与评估 → Gymnasium → 任务 + MuJoCo 执行
部署入口       → 应用 → 部署阶段      → 策略适配 + 视觉定位
                         ↓
                  米制请求 → 笛卡尔伺服 → RealMan SDK
                         ↑          ↓
                   本体反馈    工位静态碰撞预测、单连接节拍、运行日志
```

## 仿真流程

1. 训练入口根据任务配置创建 Gymnasium 环境、模型和回调。桌面抓取从六轴零位按传统路径运动至固定观察位，可按已有训练配置恢复验证过的启动缓存。
2. `reset` 用固定的随机数调用次序采样方块坐标。视觉模式使用与真机相同的定位与 29 维观测编码。单帧模式从首帧和后续本体数据估计物体状态。
3. PPO 产生归一化动作。笛卡尔执行器按合同换算成 m/rad，平滑并检查 IK、关节速度和碰撞，再按原物理步长推进 MuJoCo。夹距通过连杆几何换算。
4. 任务计算奖励和物理保持判据。训练定期保存权重、环境配置、观测和动作契约、优化状态。评估使用完整物理复位，并核对权重和计数器。

## 现场流程

当前默认 CLI 读取 [工位清单](../configs/realman/deployment.json)，依次完成配置校验、传统 MoveJ 到观察位、视觉定位、PPO Reach、停稳复拍、PPO Lift、止停及独立验收。详细坐标和控制权约定见 [现场流程](realman_ppo_deployment.md)。

RealMan SDK 使用单线程模式和独占连接。机械臂与夹爪按原顺序查询，控制循环使用主机单调时钟和已有的 SDK 超时参数。每周期优先留出反馈时间，缺测按原预算恢复。运动指令回执超时进入止停路径。两端都可加载 MuJoCo 装配，真机预检使用 `WorkcellCollision` 的独立静态探针，真机运动仅由控制器执行。

## 坐标和检查点

内部长度用 m，仿真关节与工具旋转用 rad，控制器关节回读用度，夹爪力按 SDK 的 g 读值。终端诊断可将距离换算成 mm。变换 `T_A_B` 将 B 系向量变到 A 系。现场 Base/Grip_plus TCP 由控制器 DH 法兰 FK 与手眼文件中的法兰到 TCP 变换组成。

`config.json` 和 `state.json` 与 `model.zip` 同目录。当前真机模式检查场景、观测顺序、动作契约、自定义策略类、已完成更新、权重指纹与标定 SHA-256。早期 BC 使用 state_dict，由归档代码实例化网络后加载。

SB3 用模块名和类名查找网络。实现位于 `rl/policies/`，`rl/cartesian_policy.py`、`rl/cartesian_reach_policy.py`、`rl/vision_policy.py` 和 `rl/ppo_tabletop.py` 保留历史导入路径。新保存的策略也沿用这些序列化名称。`rl/ppo.py`、`rl/ppo_cartesian.py` 和 `rl/ppo_insertion.py` 继续提供原有的模型加载函数。

两个早期几何视觉实验使用 `realman_d435_near_faces_cube_v1`。可通过 SB3 的 `PPO.load(path, device="cpu")` 加载权重，使用原观测离线推理。复现完整实验需要对应的 `source_snapshot.zip`。当前仿真评估和真机部署仍核对各自的传感器及策略契约。
