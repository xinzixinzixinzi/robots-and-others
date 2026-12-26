"""Verify saved smoke policies and the actual GUI -> subprocess -> checkpoint path."""
import json
from pathlib import Path
import sys
import time
import tkinter as tk

import numpy as np

from dashboard import Dashboard
from registry import HERE, robots
from train import load_bundle, resolve_checkpoint, write_json


def verify_policies():
    results = []
    for entry in robots():
        if entry.get('unavailable'):
            continue
        candidates = sorted((HERE / 'smoke_runs').glob(f'{entry["id"]}_*/final/config.json'),
                            key=lambda p: p.stat().st_mtime)
        if not candidates:
            raise AssertionError('Missing trained policy: ' + entry['id'])
        path = candidates[-1].parent
        model, env, config = load_bundle(path)
        try:
            assert model._n_updates > 0, 'PPO never updated the policy'
            count = env.obs_rms.count
            mean = env.obs_rms.mean.copy()
            env.seed(1234)
            obs = env.reset()
            initial = obs.copy()
            action, _ = model.predict(obs, deterministic=True)
            action0 = action.copy()
            total = 0.
            steps = 0
            for steps in range(1, 501):
                action, _ = model.predict(obs, deterministic=True)
                obs, rewards, dones, infos = env.step(action)
                assert np.isfinite(obs).all() and np.isfinite(rewards).all()
                assert not infos[0].get('numerical_failure', False)
                total += float(rewards[0])
                if dones[0]:
                    break
            assert dones[0], 'Episode did not end'
            np.testing.assert_array_equal(mean, env.obs_rms.mean)
            assert count == env.obs_rms.count, 'Evaluation changed normalization statistics'
            row = dict(robot=entry['id'], updates=model._n_updates, trained_steps=model.num_timesteps,
                       evaluation_steps=steps, evaluation_reward=total, reload='passed', normalization_frozen=True)
        finally:
            env.close()
        second, env2, _ = load_bundle(path)
        try:
            env2.seed(1234)
            obs2 = env2.reset()
            np.testing.assert_array_equal(initial, obs2)
            action2, _ = second.predict(obs2, deterministic=True)
            np.testing.assert_array_equal(action0, action2)
        finally:
            env2.close()
        results.append(row)
        print(json.dumps(row), flush=True)
    write_json(HERE / 'verification/policy_roundtrip.json', {'passed': len(results), 'results': results})


def verify_dashboard():
    root = tk.Tk()
    app = Dashboard(root)
    root.update()
    assert len(app.tree.get_children()) == len(robots())
    assert app.tree.selection() == ('5',)
    # All major controls must be inside the client window at the default size.
    for widget in (app.tree, app.run_box, app.log, app.progress):
        assert widget.winfo_rootx() >= root.winfo_rootx()
        assert widget.winfo_rooty() + widget.winfo_height() <= root.winfo_rooty() + root.winfo_height()
    root.withdraw()
    destination = HERE / 'verification/gui_runs'
    app.launch(['train', '--robots', '5', '--steps', '64', '--rollout', '32',
                '--episode-seconds', '.2', '--output', str(destination)])
    deadline = time.monotonic() + 60
    while app.process is not None and time.monotonic() < deadline:
        root.update()
        time.sleep(.03)
    try:
        assert app.process is None, 'GUI subprocess did not finish'
        runs = list(destination.glob('*/final/policy.zip'))
        assert runs, 'GUI did not save a policy'
        assert '任务结束' in app.status.get(), app.status.get()
        write_json(HERE / 'verification/dashboard.json', {'passed': True, 'models': len(robots()),
                   'task_launch': 'passed', 'checkpoint_created': True, 'layout_bounds': 'passed'})
    finally:
        if app.process:
            app.stop()
        root.destroy()


if __name__ == '__main__':
    verify_policies()
    verify_dashboard()
    print('All policy reload and dashboard integration checks passed.', flush=True)
