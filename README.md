# RealMan RL Sim-to-Real

RML63II-6FB、EG2-4C2 和腕部 D435。三个任务共享 MuJoCo 场景加载、运动学和 SB3 PPO。真机只提供已有的 Reach → Lift 流程。Insertion 目前只在仿真中运行。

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
python scripts/evaluate.py insertion --seeds 108 122 144 130238 120110
python scripts/evaluate.py insertion --base --seeds 108 122 144 130238 120110
python scripts/evaluate.py lift --seed 707600 --render
python scripts/evaluate.py insertion --seed 108 --gif outputs/insertion.gif
```

默认从 `models/<任务>/` 加载 `model.zip`、`config.json` 和 `state.json`。只加载可信文件。可通过 `--model` 指向新训练的 ZIP。默认结果只写终端，指定 `--json` 保存汇总，指定 `--trace` 保存逐步 JSONL，输出路径须为新文件。

| 任务 | 正式权重来源 | 任务判定 |
|---|---|---|
| Reach | `random_start_multi_20cm_seed2027_continue` | 随机起点，连续达到五个目标 |
| Lift | `pure_transfer_seed19609_initial_rgbd_contact` 的第 8192 步 | 首帧 RGB-D 和本体反馈，独立核对真实物块的净空、接触和保持时间 |
| Insertion | `force_4127` | 初始视觉、力觉历史和接触引导，逐物理步检查边界与稳定插入 |

每个模型目录的 `evaluation.json` 保留当时的最终评估。对照当前 6FB 场景请看同一文件的 `replay_6fb`。历史 Reach 结果与当前场景有逐步差异。

Insertion 的 `--base` 仅将 PPO 残差置零，使用同一物理环境与终止判据。默认 `initial_only`。传统模式可加 `--observation-mode wrist_hsv`，正式 PPO 始终使用自身保存的观测模式。用相同种子、`--level` 和 `--uncertainty` 做对照。

## 训练与测试

```bash
python scripts/train.py reach
python scripts/train.py lift --init-model models/lift/model.zip
python scripts/train.py insertion --init-model models/insertion/model.zip
python -m unittest discover -s tests
```

训练默认值来自 `configs/<任务>.json`，命令行覆盖仅对本次运行生效。Reach 与 Lift 的 `--init-model` 迁移策略权重并重建优化器。未指定初始模型时，Lift 从正式 Reach 迁移臂分支。Insertion 续训保留优化器和计数，沿用模型的并行数、采样步长和批量大小。

训练按完整 PPO 更新计步，`--steps` 会向上取整到 `n_envs × n_steps` 的整数倍。终端和 CSV 显示最近 100 个已完成回合的成功率、平均回报、任务指标和耗时。每次运行只生成 `outputs/<任务>_<时间>/train.csv` 和 `final/`。需要中途保存时指定 `--checkpoint-every N`，单位为完整更新次数。测试使用临时目录，不会覆盖正式模型。

## 现场检查与部署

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
