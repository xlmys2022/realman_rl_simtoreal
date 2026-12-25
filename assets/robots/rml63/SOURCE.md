# RML63II-6FB 资产与实机参数

## 型号核实

控制器只读查询返回 `arm_model=3`（`RM_MODEL_RM_63_II_E`）、`force_type=3`（`RM_MODEL_RM_ISF_E`）、六轴、第三代控制器。SDK 高层显示 `RML_63`，其字符串转换把多个构型合并。实机报告的产品型号为 `RML63-6FB`。官方 6FB 本体没有 `-V` 相机附件。项目默认采用 `RML63II-6FB`。[厂家构型与 MDH](https://develop.realman-robotics.com/robot/robotParameter/RML63OntologyParameters/) · [SDK 枚举](https://develop.realman-robotics.com/robot/apic/type/) · [控制器回包](../../../real_data/communication/controller_readback.json)

官方 II 型 `d1` 为 172 mm，III 型为 162.5 mm。同为 II 型时，6FB、6FB-V、6F-V 的原始 J6 轴向长度分别为 132.3、154.8、166.6 mm。实机读回的 `d6` 为 **132.2 mm**。工作系 `Base`、工具系 `Arm_Tip` 均为单位变换，近零位回包对应基座系法兰。用实机 DH 计算时，两组近零位样本的位置差约 0.0051 mm 和 0.0093 mm。这个对照范围是两组近零位，工作空间内的真机绝对精度需要更多实测位姿。[读取 DH 的厂家接口](https://develop.realman-robotics.com/robot/apipython/classes/tipVelocityParameters/)

## 原始资源与生成

- 上游 [RealManRobot/rm_models](https://github.com/RealManRobot/rm_models) 固定提交 `776c1a7dd668ba67bfb03636015c59c8ef6e1b43`，路径为 `RML63/urdf/RML63II/RML63II-6FB`。
- `upstream/` 中的 URDF、七个 STL、`package.xml` 和许可证保持该提交的原始字节。读取官方 Git 对象后逐项核对 blob SHA-1，`SHA256SUMS` 保留相应 SHA-256。
- `rml63_mujoco.urdf` 使用本地 mesh 路径，保留上游质量、惯量、碰撞网格和力矩字段。关节原点与机械零位旋转取控制器读回的改进 DH。`lower/upper/velocity` 来自回包的度与度每秒，转换为弧度与弧度每秒。模型有七个连杆和六个转动关节。
- `rml63_dynamics.xml` 将兼容 URDF 转为带六个位置伺服的 MJCF。已有 `home` 关键帧用于 Reach。桌面完整任务仍实际从零角启动。设备的打包关节角未读到，未设为仿真关键帧。
- 动力学场景保留原有的 `base_link` / `link_1` 同轴装配排除。它只消除原始凸包在连接处的 2.73 mm 重叠。其余自碰撞、桌面、夹爪和物体碰撞按任务的原规则计算。

## 坐标系与场景

Reach 由 `scene.xml` 包含 `rml63_dynamics.xml`。`ee_site` 位于法兰原点，关节角为 rad，位置为 m。Lift、Insertion 通过各自的独立场景使用同一组官方网格。法兰、Grip_plus 和相机光学系的实际区别及现场测量见 [实测说明](../../../real_data/README.md)。`upstream` 保留官方许可证。
