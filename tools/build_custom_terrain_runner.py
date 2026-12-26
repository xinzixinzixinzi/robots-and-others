"""Create a terrain-aware copy of the existing CTS runtime, preserving control math."""
from pathlib import Path
import json

BUNDLE = Path(r'D:\mujoco\models\23\thunder_cts_moe_v21_model34822_bundle_20260922')

def main():
    source = (BUNDLE / 'runtime' / 'run_cts_mujoco.py').read_text(encoding='utf-8')
    def replace(old, new):
        nonlocal source
        if old not in source:
            raise RuntimeError(f'Expected source block missing: {old[:80]}')
        source = source.replace(old, new)
    replace('    first = model.geom(f"terrain_test_stairs_{stairs_cm}cm_step_01")',
            '    if not any(model.geom(i).name == f"terrain_test_stairs_{stairs_cm}cm_step_01" for i in range(model.ngeom)):\n        return None\n    first = model.geom(f"terrain_test_stairs_{stairs_cm}cm_step_01")')
    replace('def reset_robot(data, qpos_ids, contract: DeploymentContract, stairs_cm: int):',
            'def reset_robot(data, qpos_ids, contract: DeploymentContract, stairs_cm: int, spawn=None, yaw_deg=0.0):')
    replace('    x, y = STAIR_SPAWNS[stairs_cm]\n    data.qpos[:3] = [x, y, contract.init_height]\n    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]',
            '    x, y = STAIR_SPAWNS[stairs_cm] if spawn is None else spawn[:2]\n    z = contract.init_height if spawn is None else spawn[2]\n    data.qpos[:3] = [x, y, z]\n    yaw = math.radians(yaw_deg)\n    data.qpos[3:7] = [math.cos(yaw/2), 0.0, 0.0, math.sin(yaw/2)]')
    replace('    return np.array([x, y, contract.init_height], dtype=np.float64)',
            '    return np.array([x, y, z], dtype=np.float64)')
    replace('reset_robot(data, qpos_ids, contract, selected_stairs)',
            'reset_robot(data, qpos_ids, contract, selected_stairs, args.spawn, args.spawn_yaw)')
    replace('print(f"Reset to {selected_stairs}cm stairs at x={start_pos[0]:.2f}, y={start_pos[1]:.2f}, yaw=0")',
            'print(f"Reset {args.terrain_name} at {start_pos.tolist()}, yaw={args.spawn_yaw}")')
    replace('print("U/J speed +/-0.1 (initial 0.8); Space stop all; R reset; 1/2/3/4 select stairs.")',
            'print("U/J speed +/-0.1 (initial 0.8); Space stop all; R reset. " + ("1/2/3/4 select stairs." if args.spawn is None else ""))')
    replace('elif pressed and key in {"1", "2", "3", "4"}:',
            'elif args.spawn is None and pressed and key in {"1", "2", "3", "4"}:')
    replace('            if data.qpos[2] < 0.18 or abs(roll) > 1.25 or abs(pitch) > 1.25:',
            '''            local_floor = 0.0
            if args.spawn is not None:
                ray_start = np.array([data.qpos[0], data.qpos[1], 10.0])
                ray_group = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
                hit_id = np.array([-1], dtype=np.int32)
                distance = mujoco.mj_ray(model, data, ray_start, np.array([0., 0., -1.]), ray_group, True, -1, hit_id)
                if distance >= 0:
                    local_floor = ray_start[2] - distance
            if data.qpos[2] - local_floor < 0.18 or abs(roll) > 1.25 or abs(pitch) > 1.25:''')
    replace('"t={:.1f}s stairs={}cm cmd=', '"t={:.1f}s terrain={} cmd=')
    replace('                            selected_stairs,\n                            command[0],',
            '                            args.terrain_name,\n                            command[0],')
    replace('            "stairs_cm": selected_stairs,',
            '            "stairs_cm": selected_stairs if args.spawn is None else None,\n            "terrain_name": args.terrain_name,\n            "spawn_xyz": start_pos.tolist(),\n            "spawn_yaw_deg": args.spawn_yaw,')
    start = source.index('        print(f"  stair_first_riser_x:')
    end = source.index('        print(f"  finite:', start)
    block = source[start:end]
    source = source[:start] + '        if progress is not None:\n' + ''.join('    '+line for line in block.splitlines(keepends=True)) + source[end:]
    replace('this report is a nominal simulation smoke test, not proof of stair traversal success.',
            'this report is a simulation diagnostic, not proof of terrain traversal success.')
    replace('    parser.add_argument("--headless", action="store_true")',
            '''    parser.add_argument("--terrain-name", default="stairs")
    parser.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--spawn-yaw", type=float, default=0.0)
    parser.add_argument("--headless", action="store_true")''')
    replace('"note": "Nominal MuJoCo smoke/diagnostic report; this is not proof of stair traversal success.",',
            '"note": "Same-policy terrain diagnostic. Not proof of terrain traversal success or real-world metric calibration.",')
    replace('        print(f"  stairs_cm: {selected_stairs}")',
            '        print(f"  terrain: {args.terrain_name}")')
    (BUNDLE / 'runtime' / 'run_custom_terrain.py').write_text(source, encoding='utf-8')
    settings = json.loads((BUNDLE/'terrains'/'DOSO'/'integration.json').read_text())
    spawn = ' '.join(str(n) for n in settings['spawn'])
    batch = rf'''@echo off
setlocal
cd /d "%~dp0"
set "SCENE_XML=%~dp0terrains\DOSO\mjcf\thunder_DOSO.xml"
"%~dp0.venv\Scripts\python.exe" -X utf8 ^
  "%~dp0runtime\run_custom_terrain.py" ^
  --bundle "%CD%" ^
  --model-path "%SCENE_XML%" ^
  --terrain-name DOSO ^
  --spawn {spawn} ^
  --report "%~dp0terrains\DOSO\last_run.json" %*
if errorlevel 1 pause
endlocal
'''
    launcher = BUNDLE/'Start_CustomTerrain.bat'
    backup = launcher.with_suffix('.bat.before_DOSO.bak')
    if launcher.exists() and not backup.exists():
        backup.write_bytes(launcher.read_bytes())
    launcher.write_bytes(batch.replace('\n','\r\n').encode('ascii'))
    print('Created custom runtime and DOSO launcher; original stair runtime preserved.')

if __name__ == '__main__':
    main()
