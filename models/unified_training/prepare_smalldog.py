"""Build a separate training MJCF from project 25; never rewrite the URDF."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'robot_project_tools'))
from build_robot_projects import (ModelSpec, parse_robot, prepare_mujoco_meshes,
                                  build_mjcf, invalid_source_inertias)


def main():
    package = ROOT / '25/smalldog_handoff_20260928/smalldog_handoff_20260928/01_urdf/smalldog_description'
    source = package / 'urdf/00-总装配体.urdf'
    out = ROOT / 'unified_training/generated/smalldog'
    out.mkdir(parents=True, exist_ok=True)
    links, joints, root = parse_robot(source)
    targets = {}
    for line in (package / 'config/standing_pose.yaml').read_text(encoding='utf-8-sig').splitlines():
        if ':' in line and not line.lstrip().startswith('#'):
            name, value = line.split(':', 1)
            targets[name.strip()] = float(value)
    meshes, records = prepare_mujoco_meshes(source, links, out / 'assets', {})
    spec = ModelSpec(25, 'smalldog', 'SmallDog', 'custom', 'quadruped', '', '', '')
    robot, scene, *_ = build_mjcf(spec, source, links, joints, root, .285, targets, meshes, out)
    report = {'source': str(source.relative_to(ROOT)), 'scene': str(scene.relative_to(ROOT)),
              'mesh_count': len(records), 'balanced_inertias': invalid_source_inertias(links),
              'limitations': ['Source joint limits and masses are provisional design values.',
                             'Generic position servos; physical motor/gearing dynamics are not calibrated.',
                             'Inherited converter collision masks disable robot self collision.']}
    (out / 'conversion.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
