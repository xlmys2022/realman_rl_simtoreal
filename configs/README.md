# 部署配置

从 [realman/deployment.json](realman/deployment.json) 加载当前工位。路径相对于清单文件。启动时可用 `--profile` 选择现场已验收清单，校验结果写入运行摘要。

- `realman/calibration/calibration.20261127.json` 保存手眼、法兰到 TCP、色彩相机序列号和 Base 水平校正。关联的 `cube_hsv.json` 保存 HSV 阈值及来源。
- `realman/calibration/gripper_gap.onsite_ppo.json` 保存开闭方向的实测 `feedback_raw` 与 `command_raw` 曲线。张开方向沿用已记录的闭合曲线。
- `realman/workcell` 保存观察段和夹持段的工作区、速度、位置、夹爪回读及验收阈值。当前默认清单保留原 20 mm 平面安全限界及两段 Z 范围。
- 控制器型号、DH、法兰装配、相机内参等跨两端共用的测量参数位于 [robot/model/realman_config.py](../src/realman_rl_simtoreal/robot/model/realman_config.py)。控制器地址、端口和接收超时由 CLI 提供。SDK 连接会核对控制器型号和读回的运动学参数。
- 训练采样与任务默认值位于 [tasks](../src/realman_rl_simtoreal/tasks)。每个检查点保存自己的环境和策略契约，部署按现场安全配置再验收。

保留了现场 JSON 的原字节。两套 `.example.json` 是填表模板。早期标定、分段验收配置和原始手眼包在 [experiments/realman](../experiments/realman/)。
