"""笛卡尔桌面模型装配与静态姿态检查。仿真和现场预测使用同一份几何定义。"""

import mujoco
import numpy as np

from ...robot.control.kinematics import rotation_vector
from ...robot.control.kinematics import ToolKinematics
from ...common.paths import TABLETOP_CARTESIAN_SCENE as DEFAULT_SCENE, TABLETOP_CARTESIAN_REALMAN_SCENE
from ...robot.perception.calibration import DEFAULT_CALIBRATION, LEGACY_CALIBRATION, load_calibration
from ...robot.model.observation_poses import REALMAN_TRANSFER_PROFILE
from ...robot.model.realman_config import REALMAN_TABLETOP
from ..devices.camera_geometry import OPTICAL_TO_MUJOCO, camera_rotation
from .grasp_contact import ContactPolicy, PAD_PENETRATION, SUPPORT_PENETRATION, UNEXPECTED_PENETRATION
from .model import load_model


class TabletopModel:
    """加载 MuJoCo 装配，提供 FK、IK 和显式的静态碰撞检查。"""

    def __init__(self,config):
        self.config=config
        self.scene_path = DEFAULT_SCENE if config.scene_profile == "legacy" else TABLETOP_CARTESIAN_REALMAN_SCENE
        self.model,self.joint_ids,self.actuator_ids=load_model(self.scene_path,gravity_compensation=True)
        self.model.opt.timestep=self.config.physics_timestep
        self._camera_source = self._configure_camera()
        if config.scene_profile == REALMAN_TRANSFER_PROFILE:
            self._configure_transfer_jaws()
        self.kinematics=ToolKinematics(self.model,tcp_site="grasp_site")
        self.contact_policy=ContactPolicy(self.model)
        self.object_qadr=int(self.model.joint('target_free').qposadr[0])
        self.object_vadr=int(self.model.joint('target_free').dofadr[0])
        self.object_body=self.model.body('target_object').id
        self.cube_half_edge = float(self.model.geom('target_box').size[2])
        self.table_height=float(self.model.body_pos[self.model.body('support').id,2]+
                                self.model.geom_size[self.model.geom('support_top').id,2])
        self.base_position=self.model.body_pos[self.model.body('base_link').id].copy()
        self._probe = mujoco.MjData(self.model)

    def _configure_camera(self):
        camera = self.model.camera('wrist_rgb').id
        rotation = camera_rotation(self.config.camera_forward_local, self.config.camera_up_local)
        mujoco.mju_mat2Quat(self.model.cam_quat[camera], rotation.ravel())
        if self.config.scene_profile == "legacy":
            self.model.cam_fovy[camera] = self.config.camera_fovy_deg
            return {}
        source = {"intrinsics": "RealSense D435 640×480", "extrinsics": "legacy_mount"}
        transfer = self.config.scene_profile == REALMAN_TRANSFER_PROFILE
        if transfer or self.config.scene_profile == "realman_hand_eye":
            default = DEFAULT_CALIBRATION if transfer else LEGACY_CALIBRATION
            calibrated = load_calibration(self.config.hand_eye_file or default)
            expected_tcp = np.eye(4)
            expected_tcp[2, 3] = REALMAN_TABLETOP.flange_tcp_m
            if (calibrated.camera_parent == "base"
                    or not np.allclose(calibrated.T_flange_tcp, expected_tcp, atol=1e-7, rtol=0)):
                raise ValueError("RealMan wrist scene requires the measured Grip_plus TCP and a flange/TCP parent")
            allowed_serials = (REALMAN_TABLETOP.camera_serial,) if transfer else (None, REALMAN_TABLETOP.camera_serial)
            if calibrated.camera_serial not in allowed_serials:
                raise ValueError("手眼标定的序列号与场景 D435 内参的来源不符")
            # 只导入物理腕部安装。Base 水平校正在真机重建时使用，仿真世界已与 Base 对齐。
            flange_color = calibrated.camera_to_flange()
            body = self.model.body('camera_link').id
            self.model.body_pos[body] = flange_color[:3, 3]
            mujoco.mju_mat2Quat(self.model.body_quat[body],
                                (flange_color[:3, :3] @ OPTICAL_TO_MUJOCO).ravel())
            self.model.cam_quat[camera] = [1, 0, 0, 0]
            source.update(extrinsics="measured_wrist_mount" if transfer else "hand_eye_candidate", parent_frame=calibrated.camera_parent,
                          calibration_sha256=calibrated.checksum())
        return source

    def _configure_transfer_jaws(self):
        # CAD 的闭合轴是 X，实机为 Grip_plus Y。旋转整棵夹爪子树，反向旋转 TCP site 保留工具坐标轴。
        half = np.sqrt(.5)
        self.model.body('4C2_baselink').quat[:] = [half, 0., 0., half]
        self.model.site('grasp_site').quat[:] = [half, 0., 0., -half]
        mujoco.mj_setConst(self.model, mujoco.MjData(self.model))

    rotation_error=staticmethod(rotation_vector)

    def reference_is_safe(self,target,*,held):
        """在独立探针数据上核对六轴角度与几何接触，不推进物理时间。"""
        q=np.asarray(target)
        limits=self.kinematics.limits
        if q.shape!=(6,) or not np.isfinite(q).all() or np.any(q<=limits[:,0]) or np.any(q>=limits[:,1]):
            return False,'joint_limit'
        self._probe.qpos[:]=self.data.qpos;self._probe.qpos[self.kinematics.qadr]=q
        mujoco.mj_forward(self.model,self._probe)
        for contact in self._probe.contact:
            category=self.contact_policy.classify(*contact.geom)
            if held and category.endswith('_pad_target'):continue
            limit=(PAD_PENETRATION if category.endswith('_pad_target') else
                   SUPPORT_PENETRATION if category=='target_support' else UNEXPECTED_PENETRATION)
            if not np.isfinite(contact.dist) or contact.dist < -limit:return False,category
        return True,None

    def path_is_safe(self,start,end):
        samples=max(51,int(np.ceil(np.max(abs(end-start))/self.config.joint_step))+1)
        return all(self.reference_is_safe(start+alpha*(end-start),held=False)[0]
                   for alpha in np.linspace(0,1,samples))
