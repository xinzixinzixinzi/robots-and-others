"""Workspace-relative robot registry, including explicit unavailable entries."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent


def robots():
    entries = []
    index = json.loads((ROOT / 'robot_projects_index.json').read_text(encoding='utf-8-sig'))
    for item in index['projects']:
        rid = str(item['project_id'])
        scene = f'{rid}/mujoco/scene.xml'
        if rid == '1':
            scene = '1/MJCF/scene.xml'
        entries.append(dict(id=rid, name=item['display_name'], category=item['category'], scene=scene))
    entries += [
        dict(id='23', name='Thunder V4', category='wheeled_quadruped', scene='23/thunder_runtime/thunder_v4_flat.xml',
             root_height=.46, joint_pose={f'{leg}_{joint}_joint': angle for leg, angles in
                [('fr', [-.2, -.93, 1.96]), ('fl', [.2, .93, -1.96]),
                 ('rr', [.2, .93, -1.96]), ('rl', [-.2, -.93, 1.96])]
                for joint, angle in zip(['hip', 'thigh', 'calf'], angles)},
             motor_kp=80., motor_kd=3.),
        dict(id='24', name='Open Duck', category='biped', scene=None,
             unavailable='Only .pt/.onnx policies found; a matching MJCF or URDF with meshes is required.'),
        dict(id='25', name='SmallDog', category='quadruped', scene='unified_training/generated/smalldog/scene.xml',
             unavailable='URDF motor effort is zero; motor torque limits and knee transmission parameters are missing.',
             note='Provisional design mass/limits; generic servos, not calibrated hardware.'),
        dict(id='arm', name='Six-axis arm', category='arm', scene='scene.xml', site='tool_center'),
        dict(id='go2_extra', name='Unitree Go2 (extra model)', category='quadruped', scene='unitree_go2/scene.xml'),
    ]
    for entry in entries:
        if entry['scene'] and not (ROOT / entry['scene']).is_file():
            entry['unavailable'] = 'Scene is missing: ' + entry['scene']
    overrides = HERE / 'robot_overrides.json'
    if overrides.exists():
        for entry in entries:
            entry.update(json.loads(overrides.read_text(encoding='utf-8')).get(entry['id'], {}))
    return entries


def robot(rid):
    matches = [r for r in robots() if r['id'] == str(rid)]
    if not matches:
        raise ValueError(f'Unknown robot: {rid}')
    entry = matches[0]
    if entry.get('unavailable'):
        raise ValueError(entry['unavailable'])
    return entry
