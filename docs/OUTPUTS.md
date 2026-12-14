# 模型与运行产物

`outputs/` 保存已有模型、日志和诊断数据。它由本地工作区管理，主线读取其中已有的检查点。新运行应使用新的输出目录。

- [默认 Reach 检查点](../outputs/reach/ppo/random_start_multi_20cm_seed2027_continue/final/model.zip)
- [默认 Lift 检查点](../outputs/grasp/ppo/tabletop_cartesian/realman_transfer/pure_transfer_seed19609_initial_rgbd_contact/checkpoints/step_00008192/model.zip)
- [真机运行目录](../outputs/validation/realman_ppo_deployment/runs/)
- [历史产物目录说明](../experiments/notes/OUTPUTS_PRE_RESTRUCTURE.md)
- [插入任务最终检查点](../outputs/insertion/residual_2027/final/model.zip) 与同目录的 `state.json`、`config.json` 配套使用。[训练记录](../outputs/insertion/residual_2027/progress.jsonl)、[物理验证](../outputs/insertion/physics.json)、[独立评估](../outputs/insertion/eval_s5.json) 和 [GIF 回放](../outputs/insertion/replays/) 保存在本地。复现方法见[插入验证](../experiments/validation/INSERTION_VALIDATION.md)。

部署读取 `model.zip`、同目录的 `config.json` 和 `state.json`。使用另一份兼容模型时请保留整个检查点目录，并经 `--validate-site` 校验。评估可用 `--json` 指定结果路径。
