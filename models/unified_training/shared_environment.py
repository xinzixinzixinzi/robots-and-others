"""A centralized Gym task: all robot actions advance one shared MjData together."""
from __future__ import annotations

import hashlib
import json

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from registry import HERE
from shared_world import build_world


class SharedWorldEnv(gym.Env):
    metadata = {'render_modes': ['human'], 'render_fps': 30}

    def __init__(self, group='all', task='stand', episode_seconds=10., speed=.3):
        self.group, self.task, self.speed = group, task, speed
        if task not in ('stand', 'walk') or episode_seconds <= 0:
            raise ValueError('Invalid shared task configuration')
        out = HERE / 'shared_scene' / group
        if not (out / 'scene.xml').exists():
            build_world(group)
        self.model = m = mujoco.MjModel.from_xml_path(str(out / 'scene.xml'))
        self.layout = json.loads((out / 'layout.json').read_text(encoding='utf-8'))['robots']
        self.signature = hashlib.sha256((out / 'scene.xml').read_bytes() + b'shared-env-v1').hexdigest()
        self.data = d = mujoco.MjData(m)
        self.home = m.key_qpos[0].copy()
        self.viewer = None
        self.frame_skip = max(1, round(.02 / m.opt.timestep))
        self.dt = self.frame_skip * m.opt.timestep
        self.max_steps = round(episode_seconds / self.dt)
        self.action_space = spaces.Box(-1., 1., shape=(m.nu,), dtype=np.float32)
        self.jids = m.actuator_trnid[:, 0]
        self.qa, self.va = m.jnt_qposadr[self.jids], m.jnt_dofadr[self.jids]
        self.gear = m.actuator_gear[:, 0]
        self.position = np.abs(m.actuator_biasprm[:, 1]) > 1e-8
        self.velocity = (~self.position) & (np.abs(m.actuator_biasprm[:, 2]) > 1e-8)
        self.motor = ~(self.position | self.velocity)
        self.low = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 0], -np.inf)
        self.high = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 1], np.inf)
        self.jlow = np.where(m.jnt_limited[self.jids], m.jnt_range[self.jids, 0], -np.inf)
        self.jhigh = np.where(m.jnt_limited[self.jids], m.jnt_range[self.jids, 1], np.inf)
        self.nominal = self.home[self.qa].copy()
        self.scale = np.zeros(m.nu)
        self.kp, self.kd = np.zeros(m.nu), np.zeros(m.nu)
        self.members = []
        for record in self.layout:
            if not record['active']:
                continue
            r = dict(record)
            r['a'] = np.array(r['actuator_ids'], dtype=int)
            if r['root_joint']:
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, r['prefix'] + r['root_joint'])
                r['body'] = int(m.jnt_bodyid[jid])
                r['root_q'] = int(m.jnt_qposadr[jid])
            else:
                r['body'], r['root_q'] = 0, None
            r['site_id'] = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, r['prefix'] + r['site'])
                            if r['site'] else -1)
            self.scale[r['a']] = r['scale']
            self.kp[r['a']], self.kd[r['a']] = r['kp'], r['kd']
            self.members.append(r)
        self.last_action = np.zeros(m.nu)
        self.alive = np.ones(len(self.members), dtype=bool)
        self.steps = 0
        self.observation_space = spaces.Box(-np.inf, np.inf,
                                           shape=(18 * len(self.members) + 3 * m.nu,), dtype=np.float32)
        self.reset(seed=42)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.home
        d.qpos[self.qa] = np.clip(self.nominal + self.np_random.uniform(-.005, .005, m.nu), self.jlow, self.jhigh)
        self.last_action[:] = 0
        self.alive[:] = True
        self.steps = 0
        for r in self.members:
            r['goal'] = np.array([self.speed if self.task == 'walk' else 0., 0., 0.])
            if r['site_id'] >= 0:
                temp = mujoco.MjData(m)
                temp.qpos[:] = self.home
                a = r['a']
                temp.qpos[self.qa[a]] = np.clip(self.nominal[a] + self.np_random.uniform(-.25, .25, len(a)), self.jlow[a], self.jhigh[a])
                mujoco.mj_forward(m, temp)
                r['goal'] = temp.site_xpos[r['site_id']].copy()
        mujoco.mj_forward(m, d)
        self._control(self.last_action)
        return self._obs(), {}

    def _state(self, r):
        if r['body'] == 0:
            return np.eye(3), np.zeros(3), np.zeros(3), 1.
        rotation = self.data.xmat[r['body']].reshape(3, 3)
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, r['body'], v, 0)
        return rotation, rotation.T @ v[3:], rotation.T @ v[:3], self.data.xpos[r['body'], 2] / r['ref_height']

    def _obs(self):
        parts = []
        for i, r in enumerate(self.members):
            a = r['a']
            rot, lin, angular, height = self._state(r)
            delta = self.data.qpos[self.qa[a]] - self.nominal[a]
            delta[self.velocity[a]] = 0
            position = self.data.xpos[r['body'], :2] if r['body'] else np.array(r['offset'][:2])
            goal = r['goal'].copy()
            if r['site_id'] >= 0:
                goal -= self.data.site_xpos[r['site_id']]
            elif self.task == 'stand':
                goal[:2] = position - r['offset'][:2]
            parts.append(np.concatenate([rot[2], lin, angular, [height], goal, position,
                                         rot[:2, 0], [float(self.alive[i])], delta,
                                         self.data.qvel[self.va[a]] * .1, self.last_action[a]]))
        return np.concatenate(parts).astype(np.float32)

    def _control(self, action):
        m, d = self.model, self.data
        targets = np.clip(self.nominal + action * self.scale, self.jlow, self.jhigh)
        ctrl = np.zeros(m.nu)
        ctrl[self.position] = targets[self.position] * self.gear[self.position]
        ctrl[self.velocity] = action[self.velocity] * self.scale[self.velocity] * self.gear[self.velocity]
        torque = self.kp * (targets - d.qpos[self.qa]) - self.kd * d.qvel[self.va]
        ctrl[self.motor] = torque[self.motor] / (self.gear[self.motor] * m.actuator_gainprm[self.motor, 0])
        d.ctrl[:] = np.clip(ctrl, self.low, self.high)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (self.model.nu,) or not np.isfinite(action).all():
            raise ValueError('Shared action vector must match all actuators')
        action = np.clip(action, -1., 1.)
        for i, r in enumerate(self.members):
            if not self.alive[i]:
                action[r['a']] = 0
        previous = self.last_action.copy()
        start, warnings = self.data.time, self.data.warning.number.copy()
        for _ in range(self.frame_skip):
            self._control(action)
            mujoco.mj_step(self.model, self.data)  # ONE physics advance for ALL robots
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self.last_action[:] = action
        numeric = (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                   or self.data.time < start + self.dt * .9 or np.any(self.data.warning.number > warnings))
        rewards = {}
        for i, r in enumerate(self.members):
            a = r['a']
            if not self.alive[i]:
                rewards[r['id']] = 0.
                continue
            rot, lin, angular, height = self._state(r)
            if r['site_id'] >= 0:
                distance = np.linalg.norm(self.data.site_xpos[r['site_id']] - r['goal'])
                value = 3. * np.exp(-distance ** 2 / .02) - .005 * np.mean(self.data.qvel[self.va[a]] ** 2)
            else:
                fallen = height < .45 or height > 1.7 or rot[2, 2] < .3
                if fallen:
                    self.alive[i] = False
                    rewards[r['id']] = -10.
                    continue
                error = np.sum((np.r_[lin[:2], angular[2]] - r['goal']) ** 2)
                pose_a = a[~self.velocity[a]]
                pose_error = np.mean((self.data.qpos[self.qa[pose_a]] - self.nominal[pose_a]) ** 2)
                value = (1. + 1.5 * max(0., rot[2, 2]) + np.exp(-((height - 1) / .25) ** 2)
                         + 2 * np.exp(-error / .25) - .1 * pose_error
                         - .05 * (lin[2] ** 2 + np.sum(angular[:2] ** 2)))
                if self.task == 'stand':
                    value -= .5 * min(4., np.sum((self.data.xpos[r['body'], :2] - r['offset'][:2]) ** 2))
            value -= .01 * np.mean(action[a] ** 2) + .02 * np.mean((action[a] - previous[a]) ** 2)
            rewards[r['id']] = float(value)
        obs = self._obs()
        reward = float(np.mean(list(rewards.values())))
        terminal = numeric or not self.alive.any()
        if numeric or not np.isfinite(obs).all() or not np.isfinite(reward):
            obs = np.nan_to_num(obs, nan=0., posinf=0., neginf=0.)
            reward, terminal = -10., True
        return obs, reward, bool(terminal), bool(self.steps >= self.max_steps and not terminal), {
            'alive': int(self.alive.sum()), 'robots': len(self.members), 'robot_rewards': rewards,
            'sim_seconds': self.steps * self.dt, 'numerical_failure': bool(numeric)}

    def render(self):
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data,
                                                       show_left_ui=False, show_right_ui=False)
            extent = max(max(abs(v) for v in r['offset'][:2]) for r in self.layout)
            self.viewer.cam.distance = max(8., extent * 3.2)
            self.viewer.cam.lookat[:] = [0., 0., .3]
            self.viewer.cam.azimuth = 90
            self.viewer.cam.elevation = -55
            self.viewer.opt.geomgroup[3] = 0  # hide translucent collision overlays
            with self.viewer.lock():
                self.viewer.user_scn.ngeom = 0
                for r in self.layout:
                    geom = self.viewer.user_scn.geoms[self.viewer.user_scn.ngeom]
                    xyz = np.array(r['offset']) + [0, -.65, .03]
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3), xyz,
                                       np.eye(3).ravel(), np.array([.9, .95, 1., 1.]))
                    geom.label = (r['id'] + ': ' + r['name'] + (' [DISPLAY ONLY]' if not r['active'] else ''))[:95]
                    self.viewer.user_scn.ngeom += 1
        if self.viewer.is_running():
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
