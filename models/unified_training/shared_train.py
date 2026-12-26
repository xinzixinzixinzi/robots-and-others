"""Train or view all robots in a single MuJoCo world using a centralized PPO policy."""
import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import time
import uuid

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.logger import configure

from registry import HERE
from shared_environment import SharedWorldEnv
from train import checkpoint, resolve_checkpoint, write_json


def make_env(config):
    return SharedWorldEnv(group=config['group'], task=config['task'],
                          episode_seconds=config['episode_seconds'], speed=config['speed'])


def load(path, training=False):
    path = resolve_checkpoint(path)
    config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    if config.get('mode') != 'shared_world':
        raise ValueError('This is not a shared-world checkpoint')
    raw = make_env(config)
    if raw.signature != config['signature']:
        raw.close()
        raise ValueError('Shared scene changed; start a new training run')
    env = VecNormalize.load(path / 'normalize.pkl', DummyVecEnv([lambda: Monitor(raw)]))
    env.training = training
    env.norm_reward = training
    model = PPO.load(path / 'policy.zip', env=env, device='cpu')
    return raw, env, model, config


class LiveCallback(BaseCallback):
    def __init__(self, raw, config, run, args):
        super().__init__()
        self.raw, self.config, self.run, self.args = raw, config, run, args
        self.last_render = self.last_status = 0.
        self.last_save = 0
        self.stopped = False

    def _on_step(self):
        now = time.monotonic()
        if self.args.live and now - self.last_render >= 1 / 20:
            self.raw.render()
            self.last_render = now
            if not self.raw.viewer.is_running():
                self.stopped = True
        if now - self.last_status >= 1.:
            write_json(self.run / 'status.json', dict(state='training', steps=self.num_timesteps,
                target_steps=self.config['target_steps'], alive=int(self.raw.alive.sum()),
                robots=len(self.raw.members), scene_models=len(self.raw.layout)))
            self.last_status = now
        if self.num_timesteps - self.last_save >= self.args.checkpoint_every:
            checkpoint(self.model, self.training_env, self.config, self.run, f'step-{self.num_timesteps}')
            self.last_save = self.num_timesteps
        if self.args.stop_file and self.args.stop_file.exists():
            self.stopped = True
        return not self.stopped


def run_train(args):
    if args.resume:
        raw, env, model, config = load(args.resume, training=True)
        config['resumed_from'] = str(resolve_checkpoint(args.resume))
    else:
        config = dict(mode='shared_world', group=args.group, task=args.task,
                      episode_seconds=args.episode_seconds, speed=args.speed, seed=args.seed)
        raw = make_env(config)
        config['signature'] = raw.signature
        config['robots'] = [r['id'] for r in raw.members]
        config['scene_models'] = len(raw.layout)
        env = VecNormalize(DummyVecEnv([lambda: Monitor(raw)]), norm_obs=True, norm_reward=True)
        env.seed(args.seed)
        model = PPO('MlpPolicy', env, device='cpu', n_steps=args.rollout,
                    batch_size=min(64, args.rollout), n_epochs=5, seed=args.seed,
                    learning_rate=3e-5, ent_coef=.001, target_kl=.01,
                    policy_kwargs={'net_arch': dict(pi=[128, 128], vf=[128, 128]), 'log_std_init': -1.})
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    run = args.output.resolve() / f'{config["group"]}_{config["task"]}_{stamp}_{uuid.uuid4().hex[:6]}'
    run.mkdir(parents=True)
    config['target_steps'] = model.num_timesteps + args.steps
    write_json(run / 'config.json', config)
    model.set_logger(configure(str(run), ['stdout', 'csv']))
    print(f'RUN_DIR={run}', flush=True)
    print(f'ONE WORLD: {len(raw.layout)} models / {len(raw.members)} active robots / {raw.model.nu} actuators', flush=True)
    cb = LiveCallback(raw, config, run, args)
    cb.last_save = model.num_timesteps
    state = 'completed'
    try:
        if args.live:
            raw.render()
        model.learn(args.steps, callback=cb, reset_num_timesteps=not bool(args.resume))
        if cb.stopped:
            state = 'stopped'
    except KeyboardInterrupt:
        state = 'stopped'
    except Exception:
        state = 'failed'
        raise
    finally:
        try:
            checkpoint(model, env, config, run, 'final')
            write_json(run / 'status.json', dict(state=state, steps=model.num_timesteps,
                        target_steps=config['target_steps'], robots=len(raw.members),
                        scene_models=len(raw.layout), alive=int(raw.alive.sum())))
        finally:
            env.close()
    return run


def preview(args):
    env = SharedWorldEnv(group=args.group)
    print(f'SCENE_READY: {len(env.layout)} models in ONE MjModel / {len(env.members)} trainable', flush=True)
    try:
        env.render()
        while env.viewer.is_running() and not (args.stop_file and args.stop_file.exists()):
            start = time.monotonic()
            if args.simulate:
                _, _, done, truncated, _ = env.step(np.zeros(env.model.nu))
                if done or truncated:
                    env.reset()
            env.render()
            time.sleep(max(.001, (env.dt if args.simulate else .033) - (time.monotonic() - start)))
    finally:
        env.close()


def play(args):
    raw, env, model, config = load(args.checkpoint)
    env.seed(1000)
    obs = env.reset()
    episodes = []
    total = 0.
    try:
        while len(episodes) < args.episodes and not (args.stop_file and args.stop_file.exists()):
            start = time.monotonic()
            if args.live:
                raw.render()
                if not raw.viewer.is_running():
                    break
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total += float(reward[0])
            if done[0]:
                episodes.append(dict(reward=total, alive=info[0]['alive'], robots=info[0]['robots'],
                                     numerical_failure=info[0]['numerical_failure']))
                total = 0.
            if args.live:
                time.sleep(max(0., raw.dt - (time.monotonic() - start)))
    finally:
        env.close()
    result = dict(group=config['group'], episodes=episodes, one_shared_world=True)
    write_json(resolve_checkpoint(args.checkpoint).parent / f'shared_evaluation_{uuid.uuid4().hex[:8]}.json', result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    v = sub.add_parser('preview')
    v.add_argument('--group', choices=['all', 'dogs'], default='all')
    v.add_argument('--simulate', action='store_true')
    v.add_argument('--stop-file', type=Path)
    t = sub.add_parser('train')
    t.add_argument('--group', choices=['all', 'dogs'], default='all')
    t.add_argument('--task', choices=['stand', 'walk'], default='stand')
    t.add_argument('--steps', type=int, default=100000)
    t.add_argument('--rollout', type=int, default=256)
    t.add_argument('--episode-seconds', type=float, default=10.)
    t.add_argument('--speed', type=float, default=.3)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--live', action='store_true')
    t.add_argument('--resume', type=Path)
    t.add_argument('--stop-file', type=Path)
    t.add_argument('--checkpoint-every', type=int, default=10000)
    t.add_argument('--output', type=Path, default=HERE / 'shared_runs')
    e = sub.add_parser('play')
    e.add_argument('checkpoint', type=Path)
    e.add_argument('--live', action='store_true')
    e.add_argument('--episodes', type=int, default=10)
    e.add_argument('--stop-file', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command == 'train':
        if args.steps <= 0 or args.rollout < 2 or args.checkpoint_every < 1:
            p.error('Invalid training step count')
        run_train(args)
    elif args.command == 'preview':
        preview(args)
    else:
        play(args)


if __name__ == '__main__':
    main()
