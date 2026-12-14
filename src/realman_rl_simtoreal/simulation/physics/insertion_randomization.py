"""仅改变侧块的对称内芯和表面接触，不修改共享场景 XML。"""
import mujoco
import numpy as np


def rail_scene(path):
    """桌面看到两条 40×8 mm 支承带，其他接触仍使用完整外形。"""
    spec = mujoco.MjSpec.from_file(str(path))
    for name in ('left', 'right'):
        body = spec.body(name+'_object')
        # 排除整块与桌面的自动碰撞，仅保留下方指定的两对。代理几何不参与质量计算。
        spec.add_exclude(bodyname1=body.name, bodyname2='support')
        pair = next(p for p in spec.pairs if p.geomname1 == name+'_box' and p.geomname2 == 'support_top')
        for i, y in enumerate((-.016, .016)):
            rail = name+'_rail_'+str(i)
            body.add_geom(name=rail, type=mujoco.mjtGeom.mjGEOM_BOX, size=[.020, .004, .020],
                          pos=[0., y, 0.], mass=0., contype=0, conaffinity=0, rgba=[0., 0., 0., 0.])
            if i == 0:
                pair.geomname1 = rail
            else:
                spec.add_pair(geomname1=rail, geomname2='support_top', condim=pair.condim,
                              solref=pair.solref, solimp=pair.solimp, friction=pair.friction)
    return spec


def apply_dynamics(model, data, conditions):
    # 40 mm 外壳减去 30 mm 同心方腔，再加均匀内芯。底面薄层只改变摩擦。
    outer, core, density = .04, .03, 1040.
    shell_mass = density*(outer**3-core**3)
    shell_inertia = density*(outer**5-core**5)/6
    pairs = {frozenset((model.geom(i).name, model.geom(j).name)): k
             for k, (i, j) in enumerate(zip(model.pair_geom1, model.pair_geom2))}
    for i, name in enumerate(('left', 'right')):
        body = model.body(name+'_object').id
        mass = conditions.masses[i]
        if mass <= shell_mass:
            raise ValueError('Side mass must exceed shell mass')
        model.body_mass[body] = mass
        model.body_inertia[body] = shell_inertia + (mass-shell_mass)*core**2/6
        # 显式对的两个切向滑动系数都要更新。正差值表示局部 +Y 支承带更涩。
        model.pair_friction[pairs[frozenset((name+'_box', 'target_box'))], :2] = conditions.peg_mu[i]
        for j, sign in enumerate((-1, 1)):
            index = pairs[frozenset((name+'_rail_'+str(j), 'support_top'))]
            model.pair_friction[index, :2] = conditions.floor_mu[i]+sign*conditions.rail_delta[i]
    mujoco.mj_setConst(model, data)


def place_peg(data, grip, tcp, tip_offset):
    """仅复位时沿指垫切面移动、绕闭合轴旋转，不向指垫法向引入穿透。"""
    x, z, pitch = grip
    rel_z = .035-tip_offset
    pose = data.joint('target_free').qpos
    pose[:3] = tcp + np.array([x+rel_z*np.sin(pitch), 0., z+rel_z*np.cos(pitch)])
    pose[3:] = [np.cos(pitch/2), 0., np.sin(pitch/2), 0.]
