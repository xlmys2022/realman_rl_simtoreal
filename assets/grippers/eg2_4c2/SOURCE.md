# EG2-4C2 来源、转换与实验装配

## 准确型号与原始资源

实际资产明确名为 **EG2-4C2**，不是把其他二指夹爪改名。来源：[RealManRobot/rm_models](https://github.com/RealManRobot/rm_models)，提交 `776c1a7dd668ba67bfb03636015c59c8ef6e1b43`，获取日期2026-11-07。原目录：`thirdparty/Two-finger Electric Gripper.urdf/`。URDF的robot名称、package名称及CAD导出CSV均为EG2-4C2，包版本1.0.0。

`upstream/`保留原始URDF、CSV、7个STL、package.xml、根LICENSE，以及因时目录的Readme和RMU01020安装板PDF，共13个文件。`upstream_manifest.json`记录原路径、固定提交raw URL、字节数、SHA256及Git blob SHA1；下载字节与固定提交树对象逐文件比对。没有下载其他型号、大型CAD或安装ROS。

许可证原文：仓库根LICENSE声明Apache-2.0；模型package.xml声明未指明变体的BSD，两者不一致，保留原文而不重新判定授权。原文件从不由生成器修改。

## 物理真实性边界

原始7个连杆质量合计 **0.0942992kg**。因时官方[产品选型手册V17](https://en.inspire-robots.com/wp-content/uploads/2024/04/Inspire-Robots-Products-Selection-Guide-V17.pdf)及任务给定参数为231g、双指总行程70mm、最大夹持力20N、全行程闭合约1.3s。现有URDF少于产品重量136.7008g，原因未确认，可能未包含完整驱动件。没有把缺失质量任意分摊到连杆，也没有缩放惯量去凑231g。

原URDF的0..0.82rad几何只对应约 **66.2173566mm** 的本项目开口定义，未达到70mm。没有扩大关节限位或修改STL。官方标称和仿真不符必须保留。原effort=1、velocity=1及SimpleTransmission reduction=1不能当作实物电机/传动标定。真实电机、减速器、摩擦、自锁、压力控制和实际装配均未确认。

## 关节、开口与参考点

令q=4C2_Joint1。Joint2、Joint5、Joint6=q，Joint3、Joint4=-q；局部轴和连接原点均保留URDF。Joint1/2/5/6范围[0,.82]rad，Joint3/4范围[-.82,0]rad。6个坐标由5条柔性等式约束耦合为一个开合输入，不是6个独立驱动器。

开口定义在两个夹指末端平面上的标记之间，沿夹爪base的X方向投影。左Link5局部点[+.0177,.006,.027]m、右Link6局部点[-.0177,.006,.027]m位于STL末端平直接触带；这不是厂家TCP。理想mimic关系下：


## 当前装配

正式场景直接使用 `upstream` 的原始网格。夹爪和相机的实测装配、控制器读回与现场验收见 [实测资料](../../../real_data/README.md)。开口几何由 `control.py` 换算，真实指令和回读分别使用 [现场双向标定](../../../real_data/calibration/gripper_gap.onsite_ppo.json)。
