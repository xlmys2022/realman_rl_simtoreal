"""基于 6FB 实测桌面安装生成三个物块均可自由运动的场景，保留原文件。"""
from hashlib import sha256
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from realman_rl_simtoreal.common.paths import INSERTION_SCENE, TABLETOP_CARTESIAN_REALMAN_SCENE
from realman_rl_simtoreal.tasks.insertion.config import (
    AREA_HALF, BLOCK, CENTER, DENSITY, PEG, SPACING, START_HEIGHT, TABLE,
)


def values(vector):
    return ' '.join(f'{v:.12g}' for v in vector)


def build():
    tree = ET.parse(TABLETOP_CARTESIAN_REALMAN_SCENE)
    root = tree.getroot()
    root.set('model', 'RML63II-6FB EG2-4C2 residual insertion')
    world = root.find('worldbody')
    flange = world.find(".//body[@name='link_6']")
    flange.remove(flange.find("body[@name='camera_link']"))
    # 与现有 realman_transfer 相同，指垫沿 Grip_plus 的 Y 轴闭合。
    flange.find(".//body[@name='4C2_baselink']").set('quat', '1 0 0 1')
    flange.find(".//site[@name='grasp_site']").set('quat', '1 0 0 -1')
    adapter = flange.find("body[@name='eg2_experimental_adapter']")
    ET.SubElement(adapter, 'site', name='wrist', size='.001', rgba='0 0 0 0')
    sensor = ET.SubElement(root, 'sensor')
    for kind in ('force', 'torque'):
        ET.SubElement(sensor, kind, site='wrist', name='wrist_' + kind)

    root.find('option').attrib.update(cone='elliptic', impratio='50')
    # 独立场景的夹持预紧，保留原驱动力矩限幅和六连杆结构。
    root.find(".//position[@name='eg2_position']").attrib.update(kp='.45', kv='.009')
    for joint in root.findall('equality/joint'):
        joint.attrib.update(solref='.003 1', solimp='.9999 .9999 .001')
    world.remove(world.find("body[@name='target_object']"))
    key = root.find('keyframe/key')
    home = key.get('qpos').split()[:12]

    def block(name, size, position, color, mask, affinity):
        # 使用均匀长方体惯量，不能沿用原目标 10 g 立方体的惯量。
        size = np.array(size)
        mass = DENSITY * size.prod()
        inertia = mass * (size @ size - size ** 2) / 12
        body = ET.SubElement(world, 'body', name=name + '_object', pos=values(position))
        ET.SubElement(body, 'freejoint', name=name + '_free')
        ET.SubElement(body, 'inertial', pos='0 0 0', mass=f'{mass:.12g}', diaginertia=values(inertia))
        ET.SubElement(body, 'geom', name=name + '_box', type='box', size=values(size / 2),
                      contype=mask, conaffinity=affinity, rgba=color)
        home.extend([values(position), '1 0 0 0'])

    block('target', PEG, (*CENTER, TABLE+START_HEIGHT+PEG[2]/2), '.97 .48 .08 1', '2', '9')
    for name, sign, color in [('left', -1, '.12 .50 .79 1'), ('right', 1, '.12 .69 .57 1')]:
        block(name, BLOCK, (CENTER[0]+sign*SPACING/2, CENTER[1], TABLE+BLOCK[2]/2), color, '16', '31')
    key.set('qpos', ' '.join(home))
    contacts = root.find('contact')
    for pair in contacts.findall('pair'):
        pair.set('friction', '.85 .85 .005 .0001 .0001' if 'pad' in pair.get('name')
                 else '.38 .38 .005 .0001 .0001')
    for a, b in [('left', 'right'), ('target', 'left'), ('target', 'right'),
                 ('left', 'support'), ('right', 'support')]:
        mu = '.38' if b == 'support' else '.28'
        ET.SubElement(contacts, 'pair', geom1=a+'_box', geom2='support_top' if b == 'support' else b+'_box',
                      condim='3', friction=f'{mu} {mu} .005 .0001 .0001',
                      solref='.005 1', solimp='.97 .998 .001')
    # 细线仅作可视化标记，既不碰撞也不阻挡物块。
    for axis in range(2):
        for sign in (-1, 1):
            pos = [*CENTER, TABLE+.0001]
            pos[axis] += sign * AREA_HALF[axis]
            half = [*AREA_HALF, .00008]
            half[axis] = .00042
            ET.SubElement(world, 'geom', type='box', pos=values(pos), size=values(half),
                          contype='0', conaffinity='0', rgba='.99 .92 .63 1')
    ET.indent(root, space='  ')
    tree.write(INSERTION_SCENE, encoding='utf-8', xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(INSERTION_SCENE))
    print(INSERTION_SCENE, model.nq, model.nv, sha256(INSERTION_SCENE.read_bytes()).hexdigest())


if __name__ == '__main__':
    build()
