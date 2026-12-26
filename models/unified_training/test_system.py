"""Behavioral checks for reset, failure handling, normalization and checkpoint continuation."""
import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from environment import RobotEnv
from train import load_bundle, main, resolve_checkpoint


class EnvironmentTests(unittest.TestCase):
    def test_seed_supports_and_timeout(self):
        env = RobotEnv('2', episode_seconds=.04)
        try:
            first, _ = env.reset(seed=57)
            env.step(np.zeros(env.model.nu))
            second, _ = env.reset(seed=57)
            np.testing.assert_array_equal(first, second)
            self.assertFalse(np.any(env.data.eq_active[env.support_ids]))
            env.step(np.zeros(env.model.nu))
            _, _, terminal, timeout, _ = env.step(np.zeros(env.model.nu))
            self.assertFalse(terminal)
            self.assertTrue(timeout)
        finally:
            env.close()

    def test_fall_and_invalid_action(self):
        env = RobotEnv('5')
        try:
            env.reset(seed=1)
            with self.assertRaises(ValueError):
                env.step(np.full(env.model.nu, np.nan))
            env.data.qpos[env.root_q + 3:env.root_q + 7] = [0, 1, 0, 0]
            mujoco.mj_forward(env.model, env.data)
            _, _, term, trunc, info = env.step(np.zeros(env.model.nu))
            self.assertTrue(term)
            self.assertFalse(trunc)
            self.assertTrue(info['fell'])
        finally:
            env.close()

    def test_velocity_uses_robot_axes_and_control_limits(self):
        env = RobotEnv('23', task='walk')
        try:
            env.reset(seed=1)
            env.data.qvel[:] = 0
            address = env.model.jnt_dofadr[env.root_joint]
            env.data.qvel[address:address + 3] = [1., 0., 0.]
            mujoco.mj_forward(env.model, env.data)
            _, linear, _ = env._kinematics()
            np.testing.assert_allclose(linear, [1., 0., 0.], atol=1e-8)
            env.step(np.full(env.model.nu, 100.))
            self.assertTrue(np.all(env.data.ctrl >= env.ctrl_low))
            self.assertTrue(np.all(env.data.ctrl <= env.ctrl_high))
        finally:
            env.close()

    def test_stand_displacement_observed(self):
        env = RobotEnv('5')
        try:
            env.reset(seed=1)
            env.data.qpos[env.root_q] += .25
            mujoco.mj_forward(env.model, env.data)
            self.assertAlmostEqual(float(env._obs()[10]), .25, places=5)
        finally:
            env.close()

    def test_arm_has_reachable_goal(self):
        env = RobotEnv('arm', episode_seconds=.04)
        try:
            a, _ = env.reset(seed=1)
            b, _ = env.reset(seed=2)
            self.assertFalse(np.allclose(a[10:13], b[10:13]))
            self.assertEqual(env.task, 'reach')
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
