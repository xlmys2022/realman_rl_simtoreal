# 独立工具

在项目已安装的 Python 环境中，从仓库根目录运行下列命令。查看器和 HSV 标定需要启用 Tkinter 的桌面会话。

## SDK 通信监控

查看现有 SDK 会话中的请求、回包和调用耗时。查看器与部署程序在同一台 Linux 主机的两个终端中运行。部署端通过环境变量开启事件发布，以下以真机只读路径检查为例。

```bash
# 查看器终端
python -I tools/communication_monitor.py

# 部署终端，CONTROLLER_IP 为现场控制器的 IPv4 地址
REALMAN_SDK_OBSERVER=1 \
  python -I scripts/deploy.py --ip "$CONTROLLER_IP" --plan-observation
```

使用自定义套接字时，在两个终端设置相同的 `REALMAN_MONITOR_SOCKET`。套接字位于当前用户的私有目录。

## 方块 HSV 标定

选取彩色相机，按实时掩膜调整 HSV 滑块。点击 **保存 HSV** 后，默认在 `real_data/calibration/` 下创建一个新目录写入 `hsv.json`。

```bash
python -I tools/calibrate_cube_hsv.py

# 可选，按现场设备编号修改 --camera
python -I tools/calibrate_cube_hsv.py --camera 0 --output-dir real_data/calibration/cube_hsv_01
```

## 预夹持插入测力

使用与正式实验相同的 [配置](../configs/realman_insertion.json)、装夹和控制器负载设置。先把机械臂手动放在工位附近、无接触且旋转路径完全空旷的位置。工具不使用视觉，不知道两侧块及其他障碍的位置。让 TCP X 水平投影与所需的 Task X 一致，或用 `--yaw-deg` 指定 Task X 在 Base 的方向角。可从插入只读预检的 `task_yaw_deg` 获取该角度。

```bash
python -I tools/test_insertion_force.py --validate-site
# 只读，观察稳态夹持和 SDK 四个六维通道
python -I tools/test_insertion_force.py --ip "$CONTROLLER_IP" --seconds 5
# 以下命令经终端确认后旋转持物并采样
python -I tools/test_insertion_force.py --ip "$CONTROLLER_IP" --execute
```

- 根据可靠夹持时的回读填 `gripper.held_feedback_raw` 和 `held_force_g` 两个正整数区间 [下限, 上限]，还须满足模式 6 和夹距校验。根据夹具、工件和设备允许载荷设置 `force.max_force_n`、`max_torque_nm`。它们限制扣除局部偏置后、SDK 测点处的力和力矩范数。空载噪声不能给出安全载荷。
- 正式插入前用已知方向的安全标定载荷在静止只读模式核对 `tool_zero_force_data` 增量。沿插入方向受阻时，工具 Fz 增量为正填 `contact_sign=1`，为负填 `-1`。确认六个分量符号一致适用。未明确力矩原点就保留 `measurement_origin_tcp_m=null`，关闭力矩微调。已知时填写从 TCP 指向 SDK 力矩测点的向量，单位 m，按 TCP 轴表达。换参考点到插入端时加上 (测点 − 插入端) × 力，单纯换表达轴时只旋转力和力矩。
- 移除标定载荷，确认净空、控制器防护和急停。输入 `TEST_FORCE` 后保持 TCP 位置，绕任务 +Y 依次到垂直、+3°、−3°、+6°、−6°，最后返回原姿态。每处停稳采 5 秒。异常时止停，不强行回起点。
- 检查 `real_data/force/<本次目录>/summary.json` 和 `samples.jsonl`。报告给出各轴中位数、噪声、回零差和相对垂直的漂移。超过噪声门限时按实测 Pitch 逐轴线性插值。每回合局部测零，不写入 SDK 零点。侧向阈值取配置下限和 1.5 倍剩余误差包络的较大者，轴向噪声须低于接触起判值。只有 `force_test_passed` 可用于插入。
- 初值 50 ms。查看 `cycle_s`、`send_interval_s`、`force_skew_s`、`max_lag_m` 和 `max_angular_lag_deg`。如实测通信余量不足，先排查链路，再在 50–100 ms 内调整 `servo.period_ms` 并重新测力。周期、装夹、末端负载设置或补偿条件变更后重新测力。读取和发送耗时均为主机侧统计，发送返回不代表已到位。

## 真机末端负载辨识

使用 RML63II-6FB 的原始六维力辨识静态质量和重心。`collect` 在操作员通过示教器调整姿态后采集只读数据，`fit` 用采集文件做离线拟合。`self-test` 用合成数据验证辨识与独立验证。真机产物写入 `real_data/force/`，合成自测结果写入 `outputs/force/`。

```bash
# 离线自检
python -I tools/identify_realman_payload.py self-test

# 现场采集，CONTROLLER_IP 为控制器的 IPv4 地址
python -I tools/identify_realman_payload.py collect --ip "$CONTROLLER_IP"

# 离线拟合，PAYLOAD_SAMPLES 为采集命令打印的 samples.jsonl 路径
python -I tools/identify_realman_payload.py fit --input "$PAYLOAD_SAMPLES"
```
