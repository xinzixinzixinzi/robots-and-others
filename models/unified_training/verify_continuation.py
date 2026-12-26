"""Exercise Windows parallel-run continuation and GUI cooperative checkpoint saving."""
import json
from pathlib import Path
import subprocess
import sys
import time
import tkinter as tk

import torch

from dashboard import Dashboard
from registry import HERE
from train import load_bundle, resolve_checkpoint, write_json


def main():
    source = max((HERE / 'runs').glob('5_*/final/config.json'), key=lambda p: p.stat().st_mtime).parent
    original, old_env, _ = load_bundle(source)
    before = original.num_timesteps
    params = {k: v.detach().clone() for k, v in original.policy.state_dict().items()}
    count = old_env.obs_rms.count
    old_env.close()
    out = HERE / 'verification/resume_runs'
    result = subprocess.run([sys.executable, '-X', 'utf8', str(HERE / 'train.py'), 'train',
                             '--resume', str(source), '--steps', '512', '--envs', '1', '--output', str(out)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', timeout=60)
    (HERE / 'verification/resume.log').write_text(result.stdout, encoding='utf-8')
    assert result.returncode == 0, result.stdout
    target = max(out.glob('*/final/config.json'), key=lambda p: p.stat().st_mtime).parent
    model, env, _ = load_bundle(target)
    try:
        assert model.num_timesteps == before + 512
        assert env.obs_rms.count > count
        assert any(not torch.equal(params[k], value) for k, value in model.policy.state_dict().items())
        continued = model.num_timesteps
    finally:
        env.close()
    root = tk.Tk()
    root.withdraw()
    app = Dashboard(root)
    stop_out = HERE / 'verification/stop_runs'
    app.launch(['train', '--robots', '5', '--steps', '100000', '--rollout', '64',
                '--output', str(stop_out)])
    deadline = time.monotonic() + 60
    sent_stop = False
    while app.process is not None and time.monotonic() < deadline:
        root.update()
        if app.current_run and not sent_stop:
            app.stop()
            sent_stop = True
        time.sleep(.03)
    try:
        assert sent_stop and app.process is None
        status_path = max(stop_out.glob('*/status.json'), key=lambda p: p.stat().st_mtime)
        status = json.loads(status_path.read_text(encoding='utf-8'))
        assert status['state'] == 'stopped', status
        assert status['steps'] < 100000
        saved = resolve_checkpoint(status_path.parent)
        model, env, _ = load_bundle(saved)
        env.close()
        write_json(HERE / 'verification/continuation.json', {'passed': True,
                   'resume_steps_before': before, 'resume_steps_after': continued,
                   'weights_changed': True, 'normalization_continued': True,
                   'gui_stop': status, 'stopped_checkpoint_reload': 'passed'})
        print('Resume and GUI stop/save passed.')
    finally:
        if app.process:
            app.stop()
        root.destroy()


if __name__ == '__main__':
    main()
