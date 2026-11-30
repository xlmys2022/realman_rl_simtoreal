"""实机安装场景和评估指标的附加 CLI 选项。"""

from argparse import BooleanOptionalAction
from pathlib import Path

from ...simulation.runtime.observation_presets import SCENE_PROFILES


def add_installation_arguments(setup, train, evaluate, render):
    """在原笛卡尔入口上注册显式场景、训练采样和指标选项。"""
    for command in (setup, train, evaluate, render):
        command.add_argument('--scene-profile', choices=SCENE_PROFILES,
                             help='选择原场景、实机安装名义场景、手眼候选或实测迁移场景')
        command.add_argument('--hand-eye-file', type=Path, help='手眼候选或迁移场景使用的本地标定文件')
    train.add_argument('--object-radius', type=float, help='桌面采样圆盘半径（m），范围 0–0.05')
    train.add_argument('--vision-estimator', choices=('near_faces',), help='实测迁移场景使用近侧面定位')
    train.add_argument('--vision-initial-only', action=BooleanOptionalAction,
                       help='只在回合开始采集 RGB-D，后续结合编码器与 TCP 更新状态估计')
    train.add_argument('--cartesian-smoothing', type=float, help='笛卡尔控制器的请求平滑系数')
    train.add_argument('--action-scale', type=float, help='限幅前单轴满幅笛卡尔位移（m）')
    train.add_argument('--visual-grasp-offset-m', type=float, help='原视觉特征中的 TCP 相对方块中心高度')
    train.add_argument('--visual-xy-deadband-m', type=float, help='原视觉特征使用的水平保持死区（m）')
    train.add_argument('--visual-z-deadband-m', type=float, help='原视觉特征使用的高度保持死区（m）')
    train.add_argument('--vision-lift-margin-m', type=float, help='仅用于视觉目标中心高度的上行余量')
    train.add_argument('--rebase-visual-inputs', action='store_true', help='按两场景桌面和方块名义位置平移旧权重的输入原点')
    evaluate.add_argument('--metrics', action='store_true', help='记录分阶段、运动和视觉评估指标')
    evaluate.add_argument('--compact', action='store_true', help='保留每回合汇总及指标，省略逐步记录')
