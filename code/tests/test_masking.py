"""Tests for the controlled exposure comparison and response assembly."""
import unittest

import numpy as np

from near_dta.masking import policies, pair_episodes, pair_replay
from near_dta.neighborhood import training_episodes
from prepare_panel import aggregate, arrays
from assemble_study import digest


class Masking(unittest.TestCase):
    def test_controls(self):
        for arm, switches in (("both", (False,False)), ("error", (True,False)),
                              ("feature", (False,True)), ("pair", (True,True))):
            self.assertEqual(policies("cold_both", "intact", arm), switches)
        for mode, intervention in (("warm","intact"), ("cold_drug","mean")):
            with self.assertRaises(ValueError):
                policies(mode, intervention, "pair")

    def test_permuted_cells(self):
        mask = np.random.default_rng(14).uniform(size=(24, 37)) < .73
        for mode in ("cold_drug","cold_target","cold_both"):
            episodes = list(training_episodes(mask, mode))
            control = list(pair_episodes(episodes, mask, 18012026))
            original, permuted = [], []
            for (s, q), (sp, qp) in zip(episodes,control,strict=True):
                self.assertEqual(s.sum(),sp.sum())
                self.assertEqual(len(q[0]),len(qp[0]))
                self.assertFalse(sp[qp].any())
                self.assertFalse((sp & ~mask).any())
                original.extend(zip(*q))
                permuted.extend(zip(*qp))
            self.assertCountEqual(original, permuted)

    def test_replay_permutation(self):
        groups = [tuple(np.array(v) for v in ep) for ep in
                  [([2,3],[4],[0,1],[5]), ([0,1],[5],[2,3],[4])]]
        perm = list(pair_replay(groups, 6))
        self.assertEqual(set(np.concatenate([ep[2] for ep in perm])), {0,1,2,3})
        for ep in perm:
            self.assertEqual(list(map(len,ep)), [2,1,2,1])
            self.assertEqual(len(np.unique(np.concatenate(ep))),6)
        with self.assertRaises(ValueError):
            list(pair_replay(groups+groups, 6))

    def test_score_separation(self):
        keys = [(0,0),(0,0),(1,0),(1,1)]
        means = aggregate(keys, [4., 6., 7., 8.])
        z = {"original__warm__"+role: np.array([k]) for role,k in
             zip(("train","valid","test"),keys[1:],strict=True)}
        fit, truth = arrays(z,means,"original","warm")
        self.assertNotIn("test_y",fit)
        self.assertEqual(set(truth), {"test_d","test_t","test_y"})
        np.testing.assert_array_equal(fit["train_y"], [5.])
        np.testing.assert_array_equal(truth["test_y"], [8.])
        z["original__warm__test"] = z["original__warm__train"]
        with self.assertRaises(ValueError):
            arrays(z,means,"original","warm")

    def test_manifest_detects_change(self):
        x = np.arange(6, dtype="<f8")
        for y in (x[::-1], x.astype("<f4"), x.reshape(3,2)):
            self.assertNotEqual(digest({"x":x}), digest({"x":y}))
        self.assertNotEqual(digest({"x":x}), digest({"y":x}))
