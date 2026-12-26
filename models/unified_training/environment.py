"""Gymnasium tasks for heterogeneous MuJoCo robots, one policy per morphology."""
from __future__ import annotations

import hashlib
import json
import math

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from registry import ROOT, robot


class RobotEnv(gym.Env):
    metadata = {'render_modes': ['human'], 'render_fps': 50}

    def __init__(self, robot_id='5', task='stand', episode_seconds=10., speed=.3,
                 render_mode=None, spec=None):
        self.specification = dict(spec or robot(robot_id))
        self.robot_id = self.specification['id']
        self.is_arm = self.specification['category'] == 'arm'
        self.task = 'reach' if self.is_arm else task
        if self.task not in ('stand', 'walk', 'reach') or (not self.is_arm and self.task == 'reach'):
            raise ValueError('Task must be stand/walk for mobile robots, reach for an arm')
        if episode_seconds <= 0 or not np.isfinite([episode_seconds, speed]).all():
            raise ValueError('Invalid episode duration or speed')
        self.render_mode = render_mode
        self.viewer = None
        self.model = m = mujoco.MjModel.from_xml_path(str(ROOT / self.specification['scene']))
        self.data = d = mujoco.MjData(m)
        self.frame_skip = max(1, round(.02 / m.opt.timestep))
        self.dt = self.frame_skip * m.opt.timestep
        self.max_steps = math.ceil(episode_seconds / self.dt)
        self.speed = speed
        self.support_ids = [i for i in range(m.neq)
                            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, i) or '')
                            == 'standing_balance_assist']
        m.eq_active0[self.support_ids] = False
        free = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if not self.is_arm and len(free) != 1:
            raise ValueError('Mobile training requires exactly one free root joint')
        self.root_joint = int(free[0]) if len(free) else None
        self.root_body = int(m.jnt_bodyid[self.root_joint]) if self.root_joint is not None else 0
        self.root_q = int(m.jnt_qposadr[self.root_joint]) if self.root_joint is not None else 0
        if not m.nu:
            raise ValueError('Model has no actuators')
        if np.any(m.actuator_forcelimited & (np.max(np.abs(m.actuator_forcerange), axis=1) < .01)):
            raise ValueError('Actuator torque is effectively zero; supply calibrated motor parameters before training')
        if np.any(m.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT):
            raise ValueError('Only scalar joint actuators are supported')
        self.jids = m.actuator_trnid[:, 0].copy()
        if np.any(~np.isin(m.jnt_type[self.jids], [mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE])):
            raise ValueError('Only hinge and slide joint control is supported')
        self.qa = m.jnt_qposadr[self.jids]
        self.va = m.jnt_dofadr[self.jids]
        self.gear = m.actuator_gear[:, 0].copy()
        if np.any(np.abs(self.gear) < 1e-8):
            raise ValueError('Zero transmission gear')
        self.position = np.abs(m.actuator_biasprm[:, 1]) > 1e-8
        self.velocity = (~self.position) & (np.abs(m.actuator_biasprm[:, 2]) > 1e-8)
        self.motor = ~(self.position | self.velocity)
        if np.any(np.abs(m.actuator_gainprm[self.motor, 0]) < 1e-8):
            raise ValueError('Motor gain must be nonzero')
        self.kp = float(self.specification.get('motor_kp', 60.))
        self.kd = float(self.specification.get('motor_kd', 3.))
        self.reset_key = -1
        for name in ('stand', 'home', 'ready'):
            key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, name)
            if key >= 0:
                self.reset_key = key
                break
        if self.reset_key < 0 and m.nkey:
            self.reset_key = 0
        self._reset_physics()
        if 'root_height' in self.specification:
            d.qpos[self.root_q + 2] = self.specification['root_height']
        for name, value in self.specification.get('joint_pose', {}).items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f'Unknown reset joint {name}')
            d.qpos[m.jnt_qposadr[jid]] = value
        mujoco.mj_forward(m, d)
        self.home = d.qpos.copy()
        self.nominal = self.home[self.qa].copy()
        self.ref_height = float(d.xpos[self.root_body, 2]) if not self.is_arm else 1.
        if self.ref_height <= .02:
            raise ValueError('A standing reset height is required')
        limited = m.jnt_limited[self.jids].astype(bool)
        self.jlow = np.where(limited, m.jnt_range[self.jids, 0], -np.inf)
        self.jhigh = np.where(limited, m.jnt_range[self.jids, 1], np.inf)
        self.ctrl_low = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 0], -np.inf)
        self.ctrl_high = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 1], np.inf)
        self.scale = np.full(m.nu, float(self.specification.get('position_scale', .3)))
        self.scale[m.jnt_type[self.jids] == mujoco.mjtJoint.mjJNT_SLIDE] = .03
        self.scale[self.velocity] = float(self.specification.get('wheel_speed_scale', 10.))
        self.pose_mask = ~self.velocity
        self.site_id = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, self.specification['site'])
                        if self.is_arm else -1)
        if self.is_arm and self.site_id < 0:
            raise ValueError('Arm needs an end-effector site')
        self.last_action = np.zeros(m.nu)
        self.goal = np.zeros(3)
        self.steps = 0
        self.action_space = spaces.Box(-1., 1., shape=(m.nu,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(13 + 3 * m.nu,), dtype=np.float32)

    def _reset_physics(self):
        if self.reset_key >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.reset_key)
        else:
            mujoco.mj_resetData(self.model, self.data)
        self.data.eq_active[self.support_ids] = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_physics()
        d, m = self.data, self.model
        d.qpos[:] = self.home
        d.qpos[self.qa] = np.clip(self.nominal + self.np_random.uniform(-.01, .01, m.nu), self.jlow, self.jhigh)
        d.qvel[:] = self.np_random.normal(0, .01, m.nv)
        self.steps = 0
        self.last_action[:] = 0
        self.goal[:] = [self.speed if self.task == 'walk' else 0, 0, 0]
        if self.is_arm:
            target = mujoco.MjData(m)
            target.qpos[:] = self.home
            target.qpos[self.qa] = np.clip(self.nominal + self.np_random.uniform(-.25, .25, m.nu), self.jlow, self.jhigh)
            mujoco.mj_forward(m, target)
            self.goal[:] = target.site_xpos[self.site_id]
        mujoco.mj_forward(m, d)
        self.start_xy = d.xpos[self.root_body, :2].copy()
        self._control(self.last_action)
        return self._obs(), {}

    def _kinematics(self):
        if self.is_arm:
            return np.array([0., 0., 1.]), np.zeros(3), np.zeros(3)
        rot = self.data.xmat[self.root_body].reshape(3, 3)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                self.root_body, velocity, 0)
        # BODY local output uses inertial axes; rotate world velocity explicitly
        # into the robot link frame so +X commands mean forward for every model.
        return rot[2, :].copy(), rot.T @ velocity[3:], rot.T @ velocity[:3]

    def _obs(self):
        up, lin, angular = self._kinematics()
        height = self.data.xpos[self.root_body, 2] / self.ref_height if not self.is_arm else 1.
        goal = self.goal - self.data.site_xpos[self.site_id] if self.is_arm else self.goal
        if self.task == 'stand':
            goal = np.r_[self.data.xpos[self.root_body, :2] - self.start_xy, 0.]
        delta = self.data.qpos[self.qa] - self.nominal
        delta[self.velocity] = 0.  # wheel angle is cyclic and irrelevant to velocity control
        return np.concatenate([up, lin, angular, [height], goal, delta,
                               self.data.qvel[self.va] * .1, self.last_action]).astype(np.float32)

    def _control(self, action):
        m, d = self.model, self.data
        targets = np.clip(self.nominal + action * self.scale, self.jlow, self.jhigh)
        ctrl = np.zeros(m.nu)
        ctrl[self.position] = targets[self.position] * self.gear[self.position]
        ctrl[self.velocity] = action[self.velocity] * self.scale[self.velocity] * self.gear[self.velocity]
        # Motor models (e.g. Thunder, Menagerie Go2) receive bounded PD torques.
        gain = m.actuator_gainprm[:, 0]
        torque = self.kp * (targets - d.qpos[self.qa]) - self.kd * d.qvel[self.va]
        ctrl[self.motor] = torque[self.motor] / (self.gear[self.motor] * gain[self.motor])
        d.ctrl[:] = np.clip(ctrl, self.ctrl_low, self.ctrl_high)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.model.nu,) or not np.isfinite(action).all():
            raise ValueError('Action must be a finite vector matching the robot actuators')
        action = np.clip(action, -1, 1)
        m, d = self.model, self.data
        before_time = d.time
        warnings_before = d.warning.number.copy()
        for _ in range(self.frame_skip):
            self._control(action)
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        self.steps += 1
        numerical_failure = (not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()
                             or d.time < before_time + self.dt * .9
                             or np.any(d.warning.number > warnings_before))
        change_cost = .02 * float(np.mean((action - self.last_action) ** 2))
        action_cost = .01 * float(np.mean(action ** 2))
        self.last_action[:] = action
        up, lin, angular = self._kinematics()
        if self.is_arm:
            distance = float(np.linalg.norm(self.goal - d.site_xpos[self.site_id]))
            reward = 3. * math.exp(-distance ** 2 / .02) - .005 * float(np.mean(d.qvel ** 2))
            terminated = numerical_failure
            info = {'distance_m': distance, 'success': distance < .04}
        else:
            height = float(d.xpos[self.root_body, 2]) / self.ref_height
            terminated = numerical_failure or height < .45 or height > 1.7 or up[2] < .3
            tracking = float(np.sum((np.r_[lin[:2], angular[2]] - self.goal) ** 2))
            pose_error = float(np.mean((d.qpos[self.qa[self.pose_mask]] - self.nominal[self.pose_mask]) ** 2))
            reward = (1. + 1.5 * max(0., float(up[2])) + math.exp(-((height - 1) / .25) ** 2)
                      + 2. * math.exp(-tracking / .25) - .1 * pose_error
                      - .05 * float(lin[2] ** 2 + np.sum(angular[:2] ** 2)))
            if self.task == 'stand':
                reward -= .5 * min(4., float(np.sum((d.xpos[self.root_body, :2] - self.start_xy) ** 2)))
            info = {'height_ratio': height, 'upright': float(up[2]), 'speed_m_s': float(lin[0]),
                    'tracking_error': tracking, 'fell': bool(terminated)}
        reward -= action_cost + change_cost
        if terminated:
            reward -= 5.
        obs = self._obs()
        if numerical_failure or not np.isfinite(obs).all() or not np.isfinite(reward):
            obs = np.nan_to_num(obs, nan=0., posinf=0., neginf=0.)
            reward, terminated = -10., True
            info['numerical_failure'] = True
        info['sim_seconds'] = self.steps * self.dt
        truncated = self.steps >= self.max_steps and not terminated
        if self.render_mode == 'human':
            self.render()
        return obs, float(reward), bool(terminated), bool(truncated), info

    def signature(self):
        m = self.model
        h = hashlib.sha256()
        h.update(json.dumps(self.specification, sort_keys=True).encode())
        h.update(b'robot-env-v1-body-frame-displacement')
        for name in ('qpos0', 'body_mass', 'body_inertia', 'body_pos', 'body_quat', 'jnt_type',
                     'jnt_axis', 'jnt_range', 'actuator_trnid', 'actuator_gear', 'actuator_gainprm',
                     'actuator_biasprm', 'actuator_ctrlrange', 'actuator_forcerange',
                     'jnt_actfrcrange', 'geom_size', 'geom_pos', 'geom_friction',
                     'geom_contype', 'geom_conaffinity', 'eq_active0'):
            h.update(np.asarray(getattr(m, name)).tobytes())
        h.update(self.home.tobytes())
        h.update(str(m.opt.timestep).encode())
        return h.hexdigest()

    def render(self):
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.cam.distance = max(1.2, self.ref_height * 3.)
        if self.viewer.is_running():
            if not self.is_arm:
                self.viewer.cam.lookat[:] = self.data.xpos[self.root_body]
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
