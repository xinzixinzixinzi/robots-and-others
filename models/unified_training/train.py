"""PPO train / resume / evaluate / play / audit commands for all registered robots."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from environment import RobotEnv
from registry import HERE, robots, robot


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def env_args(config):
    return dict(robot_id=config['robot_id'], task=config['task'],
                episode_seconds=config['episode_seconds'], speed=config['speed'], spec=config['robot'])


def factory(config, rank=0):
    def make():
        return Monitor(RobotEnv(**env_args(config)))
    return make


def vector(config, count=1, parallel=False):
    constructors = [factory(config, i) for i in range(count)]
    return SubprocVecEnv(constructors, start_method='spawn') if parallel and count > 1 else DummyVecEnv(constructors)


def checkpoint(model, env, config, run, label):
    # Each checkpoint is a matched policy + normalization + task configuration.
    target = run / label
    temp = run / ('.saving-' + uuid.uuid4().hex)
    temp.mkdir()
    model.save(temp / 'policy.zip')
    env.save(temp / 'normalize.pkl')
    write_json(temp / 'config.json', dict(config, total_timesteps=model.num_timesteps))
    temp.rename(target)
    write_json(run / 'latest.json', {'checkpoint': label})
    return target


class SaveAndStop(BaseCallback):
    def __init__(self, run, config, stop_file, interval):
        super().__init__()
        self.run, self.config, self.stop_file, self.interval = run, config, stop_file, interval
        self.last_save = 0
        self.last_status = 0.
        self.stopped = False

    def _on_step(self):
        if time.monotonic() - self.last_status > 2:
            write_json(self.run / 'status.json', {'state': 'training', 'steps': self.num_timesteps,
                       'target_steps': self.config['target_steps'], 'robot': self.config['robot_id']})
            self.last_status = time.monotonic()
        if self.num_timesteps - self.last_save >= self.interval:
            checkpoint(self.model, self.training_env, self.config, self.run, f'step-{self.num_timesteps}')
            self.last_save = self.num_timesteps
        self.stopped = self.stop_file is not None and self.stop_file.exists()
        return not self.stopped


def resolve_checkpoint(path):
    path = Path(path).resolve()
    if (path / 'latest.json').exists():
        path = path / json.loads((path / 'latest.json').read_text(encoding='utf-8'))['checkpoint']
    for filename in ('policy.zip', 'normalize.pkl', 'config.json'):
        if not (path / filename).is_file():
            raise ValueError(f'Incomplete checkpoint: {path / filename}')
    return path


def load_bundle(path, *, count=1, parallel=False, training=False, device='cpu'):
    path = resolve_checkpoint(path)
    config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    probe = RobotEnv(**env_args(config))
    try:
        if probe.signature() != config['signature']:
            raise ValueError('Model changed since checkpoint; start a new run for this model')
    finally:
        probe.close()
    env = VecNormalize.load(path / 'normalize.pkl', vector(config, count, parallel))
    env.training = training
    env.norm_reward = training
    model = PPO.load(path / 'policy.zip', env=env, device=device)
    return model, env, config


def train_one(rid, args):
    if args.resume:
        model, env, config = load_bundle(args.resume, count=args.envs, parallel=args.parallel,
                                        training=True, device=args.device)
        rid = config['robot_id']
        config['resumed_from'] = str(resolve_checkpoint(args.resume))
    else:
        spec = robot(rid)
        task = 'reach' if spec['category'] == 'arm' else args.task
        config = dict(schema=1, robot_id=rid, robot=spec, task=task, episode_seconds=args.episode_seconds,
                      speed=args.speed, seed=args.seed, algorithm='PPO', device=args.device)
        probe = RobotEnv(**env_args(config))
        config['signature'] = probe.signature()
        config['support_constraints_disabled'] = len(probe.support_ids)
        probe.close()
        env = VecNormalize(vector(config, args.envs, args.parallel), norm_obs=True, norm_reward=True,
                           clip_obs=10.)
        env.seed(args.seed)
        model = PPO('MlpPolicy', env, device=args.device, seed=args.seed, verbose=1,
                    n_steps=args.rollout, batch_size=min(64, args.rollout * args.envs), n_epochs=5,
                    learning_rate=3e-4, ent_coef=.005,
                    policy_kwargs={'net_arch': dict(pi=[128, 128], vf=[128, 128]), 'log_std_init': -.7})
    run = args.output.resolve() / f'{rid}_{config["task"]}_{datetime.now(timezone(timedelta(hours=8))):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}'
    run.mkdir(parents=True, exist_ok=False)
    config['target_steps'] = model.num_timesteps + args.steps
    write_json(run / 'config.json', config)
    model.set_logger(configure(str(run), ['stdout', 'csv']))
    cb = SaveAndStop(run, config, args.stop_file, args.checkpoint_every)
    cb.last_save = model.num_timesteps
    state = 'completed'
    print(f'RUN_DIR={run}', flush=True)
    try:
        model.learn(total_timesteps=args.steps, callback=cb, reset_num_timesteps=not bool(args.resume))
        if cb.stopped:
            state = 'stopped'
    except KeyboardInterrupt:
        state = 'interrupted'
    except Exception:
        state = 'failed'
        raise
    finally:
        try:
            checkpoint(model, env, config, run, 'final')
            write_json(run / 'status.json', {'state': state, 'steps': model.num_timesteps,
                       'target_steps': config['target_steps'], 'robot': rid})
        finally:
            env.close()
    return {'robot': rid, 'run': str(run), 'state': state, 'steps': model.num_timesteps}


def evaluate(path, episodes=3, seed=1000, play=False):
    model, env, config = load_bundle(path)
    raw = env.venv.envs[0].unwrapped
    rows = []
    env.seed(seed)
    obs = env.reset()
    elapsed, total = 0, 0.
    try:
        while len(rows) < episodes:
            start = time.perf_counter()
            if play:
                raw.render()
                if not raw.viewer.is_running():
                    break
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            elapsed += 1
            total += float(reward[0])
            if done[0]:
                rows.append(dict(episode=len(rows), reward=total, steps=elapsed,
                                 sim_seconds=elapsed * raw.dt,
                                 terminated=not info[0].get('TimeLimit.truncated', False),
                                 metrics={k: v for k, v in info[0].items()
                                          if k not in ('terminal_observation', 'episode')}))
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
                elapsed, total = 0, 0.
            if play:
                time.sleep(max(0., raw.dt - (time.perf_counter() - start)))
    finally:
        env.close()
    result = {'robot': config['robot_id'], 'task': config['task'], 'seed': seed,
              'checkpoint': str(resolve_checkpoint(path)), 'episodes': rows,
              'mean_reward': float(np.mean([r['reward'] for r in rows])) if rows else None,
              'note': 'Short pipeline verification is not evidence of a converged skill.'}
    kind = 'playback' if play else 'evaluation'
    write_json(resolve_checkpoint(path).parent / f'{kind}_{seed}_{uuid.uuid4().hex[:8]}.json', result)
    return result


def audit(args):
    result = []
    for spec in robots():
        row = dict(id=spec['id'], name=spec['name'])
        if spec.get('unavailable'):
            row.update(status='unavailable', reason=spec['unavailable'])
        else:
            env = None
            try:
                env = RobotEnv(spec['id'])
                check_env(env, warn=True, skip_render_check=True)
                env.reset(seed=42)
                rng = np.random.default_rng(42)
                episodes = 0
                for _ in range(args.steps):
                    obs, reward, term, trunc, info = env.step(rng.uniform(-.15, .15, env.model.nu))
                    assert np.isfinite(obs).all() and np.isfinite(reward)
                    assert not info.get('numerical_failure'), 'MuJoCo numerical warning/reset'
                    assert not np.any(env.data.eq_active[env.support_ids]), 'Root support still active'
                    if term or trunc:
                        episodes += 1
                        env.reset()
                row.update(status='passed', action_dim=env.model.nu, observation_dim=env.observation_space.shape[0],
                           disabled_supports=len(env.support_ids), resets=episodes, tested_steps=args.steps)
            except Exception as exc:
                row.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
            finally:
                if env is not None:
                    env.close()
        result.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    write_json(args.report, {'robots': result, 'passed': sum(r['status'] == 'passed' for r in result),
                           'failed': sum(r['status'] == 'failed' for r in result),
                           'unavailable': sum(r['status'] == 'unavailable' for r in result)})
    return 1 if any(r['status'] == 'failed' for r in result) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    a = sub.add_parser('audit')
    a.add_argument('--steps', type=int, default=100)
    a.add_argument('--report', type=Path, default=HERE / 'audit.json')
    t = sub.add_parser('train')
    t.add_argument('--robots', default='5', help='Comma-separated IDs or all (separate policies, sequential queue)')
    t.add_argument('--task', choices=['stand', 'walk'], default='stand')
    t.add_argument('--steps', type=int, default=100000)
    t.add_argument('--envs', type=int, default=1)
    t.add_argument('--parallel', action='store_true', help='Use spawn subprocesses for copies of one robot')
    t.add_argument('--rollout', type=int, default=512)
    t.add_argument('--episode-seconds', type=float, default=10.)
    t.add_argument('--speed', type=float, default=.3)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    t.add_argument('--checkpoint-every', type=int, default=10000)
    t.add_argument('--output', type=Path, default=HERE / 'runs')
    t.add_argument('--stop-file', type=Path)
    t.add_argument('--resume', type=Path, help='Run folder or complete checkpoint folder')
    for command in ('eval', 'play'):
        p = sub.add_parser(command)
        p.add_argument('checkpoint', type=Path)
        p.add_argument('--episodes', type=int, default=3 if command == 'eval' else 1000)
        p.add_argument('--seed', type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'list':
        print(json.dumps(robots(), ensure_ascii=False, indent=2))
    elif args.command == 'audit':
        return audit(args)
    elif args.command in ('eval', 'play'):
        evaluate(args.checkpoint, args.episodes, args.seed, args.command == 'play')
    else:
        if min(args.steps, args.envs, args.rollout, args.checkpoint_every) <= 0 or args.rollout * args.envs < 2:
            parser.error('Positive counts and at least two samples per rollout are required')
        if args.device == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA PyTorch is unavailable; use --device cpu')
        ids = [r['id'] for r in robots() if not r.get('unavailable')] if args.robots == 'all' else args.robots.split(',')
        if args.resume:
            ids = ['resume']
        summary = []
        batch_id = uuid.uuid4().hex[:10]
        for rid in ids:
            if args.stop_file and args.stop_file.exists():
                break
            try:
                row = train_one(rid.strip(), args)
                summary.append(row)
                if row['state'] != 'completed':
                    break
            except Exception as exc:
                traceback.print_exc()
                summary.append({'robot': rid, 'state': 'failed', 'error': str(exc)})
            write_json(args.output / f'batch-{batch_id}.json', summary)
        write_json(args.output / f'batch-{batch_id}.json', summary)
        return 1 if any(r['state'] == 'failed' for r in summary) else 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
