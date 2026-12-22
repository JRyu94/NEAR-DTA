"""CPU-only synthetic checks for NEAR-DTA combination and validation decisions."""
import unittest

import numpy as np

from near_dta import MODES
from near_dta.refinement import (
    calibration_parts, fit_base, partitions, predict_corrections,
    select_late, select_structural,
)


class Refinement(unittest.TestCase):
    def setUp(self):
        self.keys = [(f"d{i}", f"t{j}") for i in range(4) for j in range(4)]
        self.y = np.zeros(16)
        self.p = np.ones(18)

    def test_early_and_late_roles(self):
        for mode in MODES:
            for split in (partitions, calibration_parts):
                a, b = split(self.keys, mode)
                self.assertFalse(np.any(a & b))
                n = 4 if mode == "cold_both" else 8
                self.assertEqual((a.sum(), b.sum()), (n, n))
                for axis, role in enumerate(("cold_drug", "cold_target")):
                    if mode in (role, "cold_both"):
                        labels = np.array(self.keys)[:, axis]
                        self.assertTrue(set(labels[a]).isdisjoint(labels[b]))
        self.assertFalse(np.array_equal(
            partitions(self.keys, "warm")[0], calibration_parts(self.keys, "warm")[0]
        ))

    def test_simplex_and_invariance_to_query_values(self):
        values = {"a": self.p, "b": -self.p}
        for mode in MODES:
            v, audit = fit_base(values, self.y, self.keys, mode)
            np.testing.assert_allclose(audit["weights"], [.5, .5], atol=1.e-12)
            np.testing.assert_allclose(v, 0., atol=1.e-12)
            changed = self.p.copy()
            changed[-1] = 300.
            v2, audit2 = fit_base(dict(values, a=changed), self.y, self.keys, mode)
            self.assertEqual(audit, audit2)
            np.testing.assert_array_equal(v[:-1], v2[:-1])

    def test_kiba_predecessor(self):
        bad = np.full(18, 20.)
        v, audit = fit_base({"a": bad}, self.y, self.keys, "cold_target",
                            kiba_predecessor=np.zeros(18))
        self.assertEqual(audit["components"], ["a", "previous"])
        self.assertAlmostEqual(sum(audit["weights"]), 1.)
        self.assertTrue(all(w >= 0 for w in audit["weights"]))
        self.assertLessEqual(np.mean(abs(v[:16])), 1.e-12)

    def test_kiba_fraction_grid(self):
        prior = np.r_[4., np.full(15, .05)]
        v, audit = fit_base({"a": -np.ones(16)}, self.y, self.keys, "warm",
                            kiba_predecessor=prior)
        self.assertAlmostEqual(audit["fraction"], .30)
        self.assertLessEqual(np.mean(abs(v)), np.mean(abs(prior)))
        self.assertLessEqual(np.mean(v**2), np.mean(prior**2))
        mix = np.column_stack((-np.ones(16), prior)) @ audit["weights"]
        self.assertGreater(np.mean(abs(prior + .31 * (mix - prior))), np.mean(abs(prior)))

    def test_structural_selection(self):
        for mode in MODES:
            v, audit = select_structural(self.p, -self.p, self.y, self.keys, mode)
            self.assertEqual(audit["alpha"], .5)
            np.testing.assert_array_equal(v, 0.)
            v, audit = select_structural(self.p, self.p, self.y, self.keys, mode)
            self.assertEqual(audit["alpha"], 0.)
            self.assertFalse(audit["accepted"])
            proposal = -self.p
            h = partitions(self.keys, mode)[1]
            proposal[:16][h] = 3.
            v, audit = select_structural(self.p, proposal, self.y, self.keys, mode)
            self.assertEqual(audit["calibrated_alpha"], .5)
            self.assertEqual(audit["alpha"], 0.)
            np.testing.assert_array_equal(v, self.p)

    def test_late_pooled_multiplier(self):
        # Two directions -1 and -2 give (1 + 2) / (1 + 4) = 0.6.
        for mode in MODES:
            candidate = dict(additive=np.zeros(18), conditional=-self.p)
            v, report = select_late(self.p, candidate, self.y, self.keys, mode)
            self.assertEqual(report["beta"], .6)
            self.assertEqual(report["chosen"], "conditional")
            np.testing.assert_allclose(v, -.2)
            h = calibration_parts(self.keys, mode)[1]
            candidate["conditional"][:16][h] = 4.
            v, report = select_late(self.p, candidate, self.y, self.keys, mode)
            self.assertEqual(report["cal_choice"], "conditional")
            self.assertEqual(report["chosen"], "previous")
            self.assertEqual(report["beta"], 0.)
            np.testing.assert_array_equal(v, self.p)

    def test_mae_tie_is_accepted_only_late(self):
        for early in (False, True):
            p = self.p.copy()
            h = (partitions if early else calibration_parts)(self.keys, "warm")[1]
            p[:16][h] = [0., 2.] * 4
            candidate = np.zeros_like(p)
            candidate[:16][h] = 1.
            if early:
                v, audit = select_structural(p, candidate, self.y, self.keys, "warm")
                self.assertFalse(audit["accepted"])
                np.testing.assert_array_equal(v, p)
            else:
                both = dict(additive=candidate, conditional=candidate)
                v, audit = select_late(p, both, self.y, self.keys, "warm")
                self.assertEqual(audit["chosen"], "additive")
                self.assertEqual(audit["beta"], 1.)
                np.testing.assert_array_equal(v, candidate)

    def test_residual_zero_and_empty(self):
        q = np.array([[3, 3], [2, 0]])
        for n in (0, 8):
            pairs = np.column_stack(np.unravel_index(np.arange(n), (4, 4)))
            preds = predict_corrections(pairs, np.ones(n), np.ones(n), q, self.p[-2:],
                                        np.eye(4), np.eye(4))
            for v in preds.values():
                np.testing.assert_array_equal(v, self.p[-2:])

    def test_empty_confirmation_rejected(self):
        for func in [select_structural, select_late]:
            arg = self.p if func is select_structural else dict(additive=self.p, conditional=self.p)
            with self.assertRaises(ValueError):
                func(self.p, arg, self.y[:1], self.keys[:1], "warm")


if __name__ == "__main__":
    unittest.main()
