"""Compose the actual robots into ONE MuJoCo model and ONE physical world."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from environment import RobotEnv
from registry import HERE, ROOT, robots


def select_robots(group='all'):
    entries = [r for r in robots() if r.get('scene') and (ROOT / r['scene']).is_file()]
    if group == 'dogs':
        entries = [r for r in entries if r['category'] in ('quadruped', 'wheeled_quadruped')]
    return entries


def freeze_display(spec):
    """Bake the missing-actuator SmallDog into a clearly labelled static exhibit."""
    spec.compiler.fusestatic = False
    model = spec.compile()
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'stand')
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    for bid in range(1, model.nbody):
        body = spec.body(model.body(bid).name)
        pid = model.body_parentid[bid]
        parent_rot = data.xmat[pid].reshape(3, 3)
        body.pos = parent_rot.T @ (data.xpos[bid] - data.xpos[pid])
        rotation = parent_rot.T @ data.xmat[bid].reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        body.quat = quat
    for collection in ('actuators', 'sensors', 'equalities', 'keys', 'joints'):
        for element in list(getattr(spec, collection)):
            spec.delete(element)
    for geom in spec.geoms:
        geom.contype = geom.conaffinity = 0


def build_world(group='all', spacing=2.3, save=True):
    entries = select_robots(group)
    cols = math.ceil(math.sqrt(len(entries)))
    rows = math.ceil(len(entries) / cols)
    parent = mujoco.MjSpec.from_string('''<mujoco model="All_robots_shared_training_world">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="0.002" integrator="implicitfast" cone="elliptic"/>
      <visual><headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35"/>
        <global offwidth="1600" offheight="1000"/><quality shadowsize="2048"/></visual>
      <asset><texture name="shared_tiles" type="2d" builtin="checker" width="512" height="512"
        rgb1="0.16 0.20 0.25" rgb2="0.20 0.25 0.30"/>
        <material name="shared_floor" texture="shared_tiles" texrepeat="20 20" reflectance="0.1"/></asset>
      <worldbody><geom name="shared_ground" type="plane" size="30 30 .1" material="shared_floor"
        contype="1" conaffinity="2147483647" friction="1 .02 .002"/>
        <light pos="0 0 10" dir="0 0 -1" directional="true"/>
      </worldbody></mujoco>''')
    records = []
    asset_files = {}
    for index, entry in enumerate(entries):
        child = mujoco.MjSpec.from_file(str(ROOT / entry['scene']))
        prefix = f'r{entry["id"]}_'
        x = ((index % cols) - (cols - 1) / 2) * spacing
        y = ((rows - 1) / 2 - index // cols) * spacing
        offset = np.array([x, y, 0.])
        record = dict(id=entry['id'], name=entry['name'], category=entry['category'], prefix=prefix,
                      offset=offset.tolist(), active=not bool(entry.get('unavailable')),
                      note=entry.get('unavailable', ''))
        if record['active']:
            template = RobotEnv(entry['id'])
            m = template.model
            joint_names = [m.joint(j).name or f'anonymous_joint_{j}' for j in range(m.njnt)]
            actuator_names = [m.actuator(a).name or f'anonymous_actuator_{a}' for a in range(m.nu)]
            for j, element in enumerate(child.joints):
                if not element.name:
                    element.name = joint_names[j]
            for a, element in enumerate(child.actuators):
                if not element.name:
                    element.name = actuator_names[a]
            record.update(home=template.home.tolist(), nominal=template.nominal.tolist(),
                          joint_names=joint_names,
                          actuator_names=actuator_names,
                          original_qadr=m.jnt_qposadr.tolist(), joint_types=m.jnt_type.tolist(),
                          root_joint=joint_names[template.root_joint] if template.root_joint is not None else None,
                          ref_height=template.ref_height, site=entry.get('site'),
                          kp=template.kp, kd=template.kd, scale=template.scale.tolist())
            template.close()
            # Different bits permit inter-robot contact without adding new
            # self-collisions to the simplified converted robot meshes.
            bit = 1 << (index + 1)
            for geom in child.geoms:
                if geom.contype or geom.conaffinity:
                    geom.contype = bit
                    geom.conaffinity = ((1 << (len(entries) + 1)) - 1) ^ bit
        else:
            freeze_display(child)
        for collection in ('keys', 'lights', 'cameras'):
            for element in list(getattr(child, collection)):
                child.delete(element)
        for equality in list(child.equalities):
            if equality.name == 'standing_balance_assist':
                child.delete(equality)
        for geom in list(child.geoms):
            if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
                child.delete(geom)
        for texture in list(child.textures):
            if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                child.delete(texture)
        # All bodies necessarily share one integrator and physics clock.
        child.option.timestep = parent.option.timestep
        child.option.integrator = parent.option.integrator
        child.option.cone = parent.option.cone
        child.option.iterations = parent.option.iterations
        child.option.tolerance = parent.option.tolerance
        child.option.impratio = parent.option.impratio
        for mesh in child.meshes:
            if mesh.file:
                asset_files[('mesh', prefix + (mesh.name or Path(mesh.file).stem))] = (Path(child.modelfiledir) / child.compiler.meshdir / mesh.file).resolve()
        for texture in child.textures:
            if texture.file:
                asset_files[('texture', prefix + (texture.name or Path(texture.file).stem))] = (Path(child.modelfiledir) / child.compiler.texturedir / texture.file).resolve()
        parent.attach(child, prefix=prefix, frame=parent.worldbody.add_frame(pos=offset))
        records.append(record)
    parent.stat.extent = max(cols, rows) * spacing * .7
    model = parent.compile()
    home = model.qpos0.copy()
    for record in records:
        if not record['active']:
            continue
        qindices = []
        for name, old_q, kind in zip(record['joint_names'], record['original_qadr'], record['joint_types']):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, record['prefix'] + name)
            if jid < 0:
                raise ValueError(f'Missing attached joint: {record["prefix"] + name}')
            new_q = model.jnt_qposadr[jid]
            width = 7 if kind == mujoco.mjtJoint.mjJNT_FREE else 4 if kind == mujoco.mjtJoint.mjJNT_BALL else 1
            home[new_q:new_q + width] = record['home'][old_q:old_q + width]
            if kind == mujoco.mjtJoint.mjJNT_FREE:
                home[new_q:new_q + 3] += record['offset']
            qindices.extend(range(new_q, new_q + width))
        record['qindices'] = qindices
        record['actuator_ids'] = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, record['prefix'] + name)
                                  for name in record['actuator_names']]
    # A ready keyframe makes the exported XML open in the same initial pose.
    parent.add_key(name='all_ready', qpos=home)
    model = parent.compile()
    if save:
        out = HERE / 'shared_scene' / group
        out.mkdir(parents=True, exist_ok=True)
        xml = ET.fromstring(parent.to_xml())
        for (tag, name), path in asset_files.items():
            element = xml.find(f'./asset/{tag}[@name="{name}"]')
            if element is not None:
                if not path.is_file():
                    raise FileNotFoundError(path)
                element.set('file', os.path.relpath(path, out).replace('\\', '/'))
        ET.indent(xml)
        ET.ElementTree(xml).write(out / 'scene.xml', encoding='utf-8', xml_declaration=True)
        (out / 'layout.json').write_text(json.dumps(dict(group=group, spacing=spacing, robots=records),
                                                   ensure_ascii=False, indent=2), encoding='utf-8')
    return model, records, home


if __name__ == '__main__':
    model, entries, home = build_world()
    print(json.dumps({'robots_in_one_model': len(entries), 'trainable': sum(r['active'] for r in entries),
                      'nq': model.nq, 'nu': model.nu, 'nbody': model.nbody}))
