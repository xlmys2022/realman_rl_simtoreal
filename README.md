# realman_rl_simtoreal

RML63II-6FB、EG2-4C2 和腕部 D435 的视觉 PPO 抓取。MuJoCo 提供训练与独立评估。真机从固定观察位定位方块，用 PPO Reach 到预夹取位，复拍后交给 PPO Lift。

## 工程结构

源码位于 [src/realman_rl_simtoreal](src/realman_rl_simtoreal)，按职责分为八个子包。

- `apps` 组织训练、可视化与部署。命令行入口位于 `scripts/train`、`scripts/evaluate`、`scripts/deploy` 等目录。
- `tasks` 按 Reach、Grasp 和 Insertion 组织 Gymnasium 环境、配置、奖励和策略接口。
- `rl` 提供算法、策略网络和模型加载。之前保存的 SB3 策略类仍能通过原路径导入。`evaluation` 独立评估策略。
- `robot` 包含本体模型、共享控制算法和视觉感知。`simulation` 推进 MuJoCo 物理，`hardware` 管理真机驱动、反馈、限幅与止停。
- `common` 提供路径、文件、指标与监控。SDK 通信监控、方块 HSV 标定和末端负载辨识入口见 [tools](tools/README.md)。

`assets` 存放模型和场景，`configs` 存放现场配置，`outputs` 存放模型与日志，`experiments` 保存历史实验。

[架构](docs/architecture.md) · [目录与文件地图](docs/FILE_MAP.md) · [模型与日志](docs/OUTPUTS.md) · [重构报告](docs/REFACTOR_REPORT.md) · [历史实验](experiments/README.md)

## 安装

使用 Python 3.11 和源代码目录的 editable 安装。以下命令从仓库根目录执行。模型、配置和输出路径都按仓库定位。

```bash
conda activate realman_rl
python -I -m pip install -e .
python -I -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -c requirements.txt -r requirements-rl.txt
python -I -m pip install -r requirements-vision.txt
```

在需要真机预检或部署的环境中，另装 D435 与 RealMan SDK。

```bash
python -I -m pip install -r requirements-hardware.txt -r requirements-vendor.txt
```

## 自由物块插入

**固定 S5 的不确定接触任务** 保留三物块与六维增量控制，加入左右独立的内芯质量、双支承带摩擦、未知夹持和固定定位偏差。规控和 PPO 共用可测信号。训练、开发诊断、独立评估与适用范围见[分区摩擦插入验证](experiments/validation/INSERTION_UNCERTAINTY_VALIDATION.md)。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2
MODEL=outputs/insertion/uncertainty/contact_2027/final/model.zip
python -I scripts/diagnostics/validate_insertion.py --uncertainty
python -I scripts/evaluate/evaluate_ppo_insertion.py --base --seeds 108 122 144 --json /tmp/insertion_guide.json
python -I scripts/evaluate/evaluate_ppo_insertion.py --model "$MODEL" --level 5 \
  --seed-start 120000 --episodes 200 --workers 8 --json /tmp/insertion_d4.json
python -I scripts/demos/render_insertion.py --base --seed 122 --output /tmp/guide_122.gif
python -I scripts/demos/render_insertion.py --model "$MODEL" --seed 122 --output /tmp/ppo_122.gif
```

使用新的输出目录训练。指定 `--uncertainty 4` 固定 S5 并从 D1 逐级训练到 D4，省略该参数时仍使用原版几何课程。

```bash
python -I scripts/train/train_ppo_insertion.py --seed 2027 --uncertainty 4 --timesteps 61440 \
  --n-envs 12 --n-steps 128 --batch-size 128 --run-dir outputs/insertion/my_contact_run
```

### 原版几何课程

MuJoCo 从稳定夹持状态开始。传统控制器负责接近、入口对准和受阻退让，六维残差 PPO 叠加位姿修正。无需相机、硬件 SDK 或 Reach/Lift 权重。详见[插入任务、物理验证与独立评估](experiments/validation/INSERTION_VALIDATION.md)。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2
python -I scripts/diagnostics/validate_insertion.py
MODEL=outputs/insertion/residual_2027/final/model.zip
python -I scripts/demos/render_insertion.py --model "$MODEL" --level 5 --seed 90060 --output /tmp/insertion.gif
python -I scripts/evaluate/evaluate_ppo_insertion.py --model "$MODEL" --level 5 \
  --seed-start 90000 --episodes 200 --workers 8 --json /tmp/insertion_eval.json
```

若本地没有检查点，或需重新训练，可在新目录运行以下命令。评估和回放时将 `MODEL` 改为新目录下的 `final/model.zip`。

```bash
python -I scripts/train/train_ppo_insertion.py --seed 2027 --timesteps 49152 \
  --n-envs 8 --n-steps 128 --batch-size 128 --run-dir outputs/insertion/my_run
```

## 仿真训练

无界面渲染可设置 `MUJOCO_GL=egl`。Reach 和 Lift 分别保存模型。使用新的输出目录保留已有检查点。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2
python -I scripts/train/train_ppo_reach.py \
  --task random_start_multi_reach_20cm --run-dir outputs/reach/ppo/my_reach
```

视觉 Lift 示例沿用现有视觉检查点做夹持高度微调。

```bash
PARENT=outputs/grasp/ppo/tabletop_cartesian/realman_transfer/pure_transfer_seed19608_initial_rgbd/checkpoints/step_00008192/model.zip
python -I scripts/train/train_ppo_tabletop_cartesian.py \
  --scene-profile realman_transfer --stage full --vision-initial-only \
  --visual-grasp-offset-m .0005 --object-radius .02 --init-model "$PARENT" \
  --seed 19609 --learning-rate .0000005 --reset-exploration --std .007 --jaw-std .014 \
  --n-envs 4 --n-steps 1024 --batch-size 256 --timesteps 8192 --eval-every 4096 \
  --run-dir outputs/grasp/ppo/tabletop_cartesian/realman_transfer/my_lift
```

## 仿真评估

以部署用 Lift 权重为例。评估从物理复位开始，独立检查夹持、离台净空和连续保持时间。Reach 评估入口为 `scripts/evaluate/evaluate_ppo_reach.py`。

```bash
LIFT=outputs/grasp/ppo/tabletop_cartesian/realman_transfer/pure_transfer_seed19609_initial_rgbd_contact/checkpoints/step_00008192/model.zip
python -I scripts/evaluate/evaluate_ppo_tabletop_cartesian.py \
  --model "$LIFT" --object-radius .02 --seed-start 707612 --episodes 1 --compact \
  --json /tmp/realman_lift_eval.json
```

## 真机部署

先离线核对工位配置和两个检查点。用 `--profile` 可选择另一份经现场验收的清单。现场执行需通过交互终端逐阶段确认。

```bash
python -I scripts/deploy/grasp_real_cube.py ppo --validate-site

# 在已设置 CONTROLLER_IP 的现场终端查看路径或执行回合。
python -I scripts/deploy/grasp_real_cube.py ppo --ip "$CONTROLLER_IP" --plan-observation
python -I scripts/deploy/grasp_real_cube.py ppo --ip "$CONTROLLER_IP" --execute
```

[真机流程与安全边界](docs/realman_ppo_deployment.md) · [工位清单与标定](configs/README.md)

## 离线检查

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2 \
  python -m unittest discover -s tests -v
```
