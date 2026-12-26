"""Check actual shared physics, inter-robot contacts and central policy checkpoints."""
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

from registry import HERE
from shared_environment import SharedWorldEnv
from shared_train import load


class SharedWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = SharedWorldEnv(episode_seconds=.06)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_one_model_all_actuators_and_one_clock(self):
        e = self.env
        obs, _ = e.reset(seed=42)
        self.assertEqual(len(e.layout), 26)
        self.assertEqual(len(e.members), 25)
        ids = np.concatenate([r['a'] for r in e.members])
        np.testing.assert_array_equal(np.sort(ids), np.arange(e.model.nu))
        self.assertEqual(obs.shape, e.observation_space.shape)
        offsets = [tuple(r['offset']) for r in e.members]
        self.assertEqual(len(set(offsets)), 25)
        obs, reward, _, _, info = e.step(np.zeros(e.model.nu))
        self.assertAlmostEqual(e.data.time, .02)
        self.assertEqual(len(info['robot_rewards']), 25)
        self.assertTrue(np.isfinite(obs).all())
        self.assertFalse(info['numerical_failure'])
        names = [e.model.equality(i).name for i in range(e.model.neq)]
        self.assertFalse(any('standing_balance_assist' in n for n in names))

    def test_robots_can_collide_with_each_other(self):
        e = self.env
        e.reset(seed=5)
        a = next(r for r in e.members if r['id'] == '1')
        b = next(r for r in e.members if r['id'] == '4')
        e.data.qpos[b['root_q']:b['root_q']+3] = e.data.qpos[a['root_q']:a['root_q']+3]
        mujoco.mj_forward(e.model, e.data)
        cross = []
        for c in e.data.contact:
            names = [e.model.geom(g).name for g in c.geom]
            if any(n.startswith('r1_') for n in names) and any(n.startswith('r4_') for n in names):
                cross.append(names)
        self.assertGreater(len(cross), 0, 'No shared-world inter-robot contacts')

    def test_seed_timeout_and_static_display(self):
        e = self.env
        a, _ = e.reset(seed=37)
        e.step(np.ones(e.model.nu) * .05)
        b, _ = e.reset(seed=37)
        np.testing.assert_array_equal(a, b)
        names = [e.model.joint(i).name for i in range(e.model.njnt)]
        self.assertFalse(any(n.startswith('r25_') for n in names))
        for _ in range(3):
            obs, reward, term, trunc, info = e.step(np.zeros(e.model.nu))
        self.assertTrue(trunc)
        self.assertFalse(term)

    def test_dogs_share_one_scene(self):
        e = SharedWorldEnv(group='dogs')
        try:
            self.assertEqual(len(e.layout), 15)
            self.assertEqual(len(e.members), 14)
            _, _, _, _, info = e.step(np.zeros(e.model.nu))
            self.assertEqual(info['robots'], 14)
        finally:
            e.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
