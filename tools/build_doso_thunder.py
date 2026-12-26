"""Build a separate DOSO scene and runner without changing the trained bundle."""
from pathlib import Path
import copy
import json
import shutil
import xml.etree.ElementTree as ET
import hashlib
import numpy as np
import mujoco

BUNDLE = Path(r'D:\mujoco\models\23\thunder_cts_moe_v21_model34822_bundle_20260922')
SOURCE = Path(r'D:\mujoco\models\26\07.environment')
DEST = BUNDLE / 'terrains' / 'DOSO'

def build():
    (DEST / 'meshes').mkdir(parents=True, exist_ok=True)
    (DEST / 'mjcf').mkdir(exist_ok=True)
    for name in ['DOSO.hfield', 'DOSO_visual.obj']:
        shutil.copy2(SOURCE / 'meshes' / name, DEST / 'meshes' / name)
    terrain = ET.parse(SOURCE / 'mjcf' / 'scene_DOSO.xml').getroot()
    preview = copy.deepcopy(terrain)
    for inc in list(preview.findall('include')):
        preview.remove(inc)
    temp = DEST / 'mjcf' / 'terrain_only.xml'
    ET.ElementTree(preview).write(temp, encoding='utf-8', xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(temp))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    h = model.hfield_data.reshape(model.hfield_nrow[0], model.hfield_ncol[0])
    gid = model.geom('DOSO_collision').id
    center = data.geom_xpos[gid]
    sx, sy, sz, _ = model.hfield_size[0]
    heights = center[2] + h * sz
    # Find a fully sampled, relatively level patch large enough for the robot.
    dx, dy = 2*sx/(h.shape[1]-1), 2*sy/(h.shape[0]-1)
    rx, ry = int(.65/dx), int(.45/dy)
    raw = np.fromfile(DEST / 'meshes' / 'DOSO.hfield', dtype='<f4', offset=8).reshape(h.shape)
    # edge-zero export fills missing samples with literal zero, which is not
    # necessarily the minimum after MuJoCo normalizes the heightfield.
    sampled = (np.abs(raw) > 1e-7) & (h > 1e-5)
    valid_values = heights[sampled]
    low, high = np.quantile(valid_values, [.2, .65])
    candidates = []
    for row in range(ry+1, h.shape[0]-ry-1, 5):
        for col in range(rx+1, h.shape[1]-rx-1, 5):
            patch = heights[row-ry:row+ry+1, col-rx:col+rx+1]
            mask = sampled[row-ry:row+ry+1, col-rx:col+rx+1]
            z = float(np.median(patch))
            if not np.all(mask) or not low <= z <= high:
                continue
            spread = float(np.ptp(patch))
            score = spread + float(np.std(patch))
            candidates.append((score, row, col, z, spread))
    if not candidates:
        raise RuntimeError('No suitable fully sampled spawn patch found')
    _, row, col, floor, spread = min(candidates)
    x = float(center[0] - sx + col*dx)
    y = float(center[1] - sy + row*dy)
    original_scene = BUNDLE / 'assets' / 'thunder_v4_visual_sync.xml'
    root = ET.parse(original_scene).getroot()
    root.set('model', 'thunder_DOSO_same_policy')
    # Resolve the original robot mesh paths relative to the new scene directory.
    asset = root.find('asset')
    for element in asset:
        if 'file' in element.attrib:
            path = (original_scene.parent / element.get('file')).resolve()
            import os
            element.set('file', os.path.relpath(path, DEST / 'mjcf').replace('\\', '/'))
    for element in terrain.find('asset'):
        if element.get('name', '').startswith('DOSO_'):
            asset.append(copy.deepcopy(element))
    world = root.find('worldbody')
    # Keep the complete robot and lights; remove the old floor and stairs.
    for element in list(world):
        if element.tag not in ('light', 'camera') and not (element.tag == 'body' and element.get('name') == 'base_link'):
            world.remove(element)
    frame = copy.deepcopy(terrain.find('worldbody').find("body[@name='DOSO_frame']"))
    pos = np.fromstring(frame.get('pos'), sep=' ')
    # Apply the same translation to appearance and collisions; spawn floor becomes z=0.
    pos[2] -= floor
    frame.set('pos', ' '.join(map(str, pos)))
    frame.find("geom[@name='DOSO_collision']").set('contype', '2')
    frame.find("geom[@name='DOSO_collision']").set('conaffinity', '1')
    world.append(frame)
    contract = json.loads((BUNDLE / 'deployment_contract.json').read_text(encoding='utf-8'))
    spawn = [x, y, float(contract['init_height'])]
    world.find("body[@name='base_link']").set('pos', ' '.join(map(str, spawn)))
    stat = root.find('statistic')
    if stat is None:
        stat = ET.SubElement(root, 'statistic')
    stat.set('center', f'{center[0]} {center[1]} 0')
    stat.set('extent', str(max(sx, sy)*1.5))
    out = DEST / 'mjcf' / 'thunder_DOSO.xml'
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding='utf-8', xml_declaration=True)
    mujoco.MjModel.from_xml_path(str(out))
    metadata = dict(source=str(SOURCE), scene=str(out), spawn=spawn, spawn_yaw_deg=0,
                    source_floor_height_m=floor, spawn_patch_height_range_m=spread,
                    translation_z_m=-floor, unit_scale=1.0,
                    policy_sha256=hashlib.sha256((BUNDLE/contract['policy']).read_bytes()).hexdigest(),
                    note='Automatic sampled spawn; physical scale inherited from Blender, not independently calibrated. Original heightfield and visual data preserved.')
    (DEST / 'integration.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2))

if __name__ == '__main__':
    build()
