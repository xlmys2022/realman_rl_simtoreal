# 独立工具

在项目已安装的 Python 环境中，从仓库根目录运行下列命令。查看器和 HSV 标定需要启用 Tkinter 的桌面会话。

## SDK 通信监控

查看现有 SDK 会话中的请求、回包和调用耗时。查看器与部署程序在同一台 Linux 主机的两个终端中运行。部署端通过环境变量开启事件发布，以下以真机只读路径检查为例。

```bash
# 查看器终端
python -I tools/communication_monitor.py

# 部署终端，CONTROLLER_IP 为现场控制器的 IPv4 地址
REALMAN_SDK_OBSERVER=realman_rl_simtoreal.common.monitoring.communication_monitor:create_publisher \
  python -I scripts/deploy/grasp_real_cube.py ppo --ip "$CONTROLLER_IP" --plan-observation
```

使用自定义套接字时，在两个终端设置相同的 `REALMAN_MONITOR_SOCKET`。套接字位于当前用户的私有目录。

## 方块 HSV 标定

选取彩色相机，按实时掩膜调整 HSV 滑块。点击 **保存 HSV** 后，默认在 `outputs/calibration/` 下创建一个新目录写入 `hsv.json`。

```bash
python -I tools/calibrate_cube_hsv.py

# 可选，按现场设备编号修改 --camera
python -I tools/calibrate_cube_hsv.py --camera 0 --output-dir outputs/calibration/cube_hsv_01
```

## 真机末端负载辨识

使用 RML63II-6FB 的原始六维力辨识静态质量和重心。`collect` 在操作员通过示教器调整姿态后采集只读数据，`fit` 用采集文件做离线拟合。`self-test` 用合成数据验证辨识与独立验证。产物写入 `outputs/calibration/force/`。

```bash
# 离线自检
python -I tools/identify_realman_payload.py self-test

# 现场采集，CONTROLLER_IP 为控制器的 IPv4 地址
python -I tools/identify_realman_payload.py collect --ip "$CONTROLLER_IP"

# 离线拟合，PAYLOAD_SAMPLES 为采集命令打印的 samples.jsonl 路径
python -I tools/identify_realman_payload.py fit --input "$PAYLOAD_SAMPLES"
```
