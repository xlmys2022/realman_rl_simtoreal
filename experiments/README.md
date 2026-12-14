# 历史实验

- [notes](notes/) 保存此前的 README、架构、训练过程、真机验收和迁移记录。
- [validation](validation/) 保存以往自动化与物理回归报告。
- [realman](realman/) 保存退役现场配置及原始手眼标定包。
- [legacy](legacy/) 保存 BC、局部夹持 PPO、旧关节空间 PPO 及其课程训练和诊断入口。旧关节 PPO 的自定义 SB3 类实现在 `rl/policies/joint.py`，通过 `rl/ppo_tabletop.py` 保留原序列化路径。

归档命令从仓库根目录用 `python -m experiments.legacy.<模块名>` 启动。例如，`python -m experiments.legacy.evaluate_ppo_tabletop --help` 可查看旧关节模型评估接口。归档文档保留当时的实验命令和参数，当前入口见 [README](../README.md)。原模型和日志继续放在 [outputs](../outputs/)。
