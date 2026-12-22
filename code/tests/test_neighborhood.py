"""Small synthetic checks for the NEAR-DTA neighborhood component. No data files."""
import unittest
from unittest.mock import patch

import numpy as np

from near_dta import ARMS, MODES, SEEDS, features, fit_predict, fit_variants, training_episodes


def panel(kind="warm"):
    """One synthetic panel with a completely unseen final row and column."""
    d, t = np.indices((24, 20))
    mask = (d < 23) & (t < 19) & ((d + 2 * t) % 5 != 0)
    y = np.where(mask, 2 + .14 * d - .1 * t + .05 * ((d * t) % 7), np.nan)
    kd = np.exp(-np.abs(np.subtract.outer(np.arange(24), np.arange(24))) / 7)
    distance = np.abs(np.subtract.outer(np.arange(20), np.arange(20)))
    kt = {"pocket": np.exp(-distance / 5), "domain": 1 - distance / 20}
    idx = {
        "warm": ([0, 1, 2], [0, 2, 4]),
        "cold_drug": ([23, 23, 23], [0, 3, 9]),
        "cold_target": ([0, 2, 8], [19, 19, 19]),
        "cold_both": ([23], [19]),
    }[kind]
    return kd, kt, y, mask, tuple(map(np.asarray, idx))


class Recorder:
    """Capture estimator inputs without fitting a tree."""
    def __init__(self, **options):
        self.options = options
        self.n_iter_ = options["max_iter"]

    def fit(self, x, y):
        self.x, self.y = x.copy(), y.copy()
        return self

    def predict(self, q):
        self.q = q.copy()
        return np.full(len(q), float(q.shape[1]))


def capture(args, kind, seed=20261204):
    record = []

    def make(**options):
        record.append(Recorder(**options))
        return record[-1]

    with patch("near_dta.neighborhood.HistGradientBoostingRegressor", side_effect=make):
        forecasts = fit_variants(*args, kind, seed=seed)
    return forecasts, record


class Neighborhood(unittest.TestCase):
    def test_small_panel_and_ties(self):
        # At (2, 2), two drugs tie on target 2 and targets 0 and 1 tie on drug 2.
        y = np.array([[np.nan, np.nan, 5.], [np.nan, np.nan, 7.], [4., 8., np.nan]])
        sim = np.ones((3, 3))
        q = (np.array([2]), np.array([2]))
        a = features(sim, {"domain": sim, "pocket": sim}, y, np.isfinite(y), q)
        self.assertEqual(a.shape, (1, 112))
        self.assertEqual(a.dtype, np.float32)
        np.testing.assert_allclose(a[0, :6], [np.log(3), 6, 2, np.log(3), 6, 1])
        np.testing.assert_array_equal(a[0, 6:38], 1)
        np.testing.assert_allclose(
            a[0, 38:52], [1, 1, 1, 1, 5, 7, 7, 7, 6, 1, 6, 1, np.log(2), 6]
        )
        np.testing.assert_array_equal(a[0, 56:60], [4, 8, 8, 8])
        np.testing.assert_allclose(a[0, 108:], [6, 4, 1, np.sqrt(2.5)])

    def test_query_order_chunk_boundary_and_hidden_values(self):
        kd, kt, y, mask, q = panel()
        before = features(kd, kt, y, mask, q)
        order = np.arange(1027)[::-1] % 3
        yy = np.where(mask, y, 987654.0)
        actual = features(kd, kt, yy, mask, (q[0][order], q[1][order]))
        np.testing.assert_array_equal(actual, before[order])

    def test_mask_integrity(self):
        kd, kt, y, mask, q = panel()
        with self.assertRaises(ValueError):
            features(kd, kt, y, mask, (np.array([1]), np.array([0])))
        with self.assertRaises(ValueError):
            features(kd, kt, y, mask, (np.array([-1]), np.array([0])))
        with self.assertRaises(ValueError):
            list(training_episodes(mask, "unknown"))
        with self.assertRaises(ValueError):
            features(kd, kt, y, np.zeros_like(mask), q)

    def test_episodes(self):
        mask = panel()[3]
        rng = np.random.default_rng(20261204)
        drugs = rng.permutation(mask.shape[0]) % 4
        targets = rng.permutation(mask.shape[1]) % 4
        pairs = rng.permutation(int(mask.sum())) % 4
        for kind in MODES:
            seen = np.zeros_like(mask, dtype=int)
            groups = list(training_episodes(mask, kind))
            self.assertEqual(len(groups), 4)
            for j, (support, q) in enumerate(groups):
                self.assertTrue(mask[q].all())
                self.assertFalse(support[q].any())
                expected = mask.copy()
                if kind == "warm":
                    expected[mask] = pairs != j
                if kind in ("cold_drug", "cold_both"):
                    expected[drugs == j] = False
                if kind in ("cold_target", "cold_both"):
                    expected[:, targets == j] = False
                np.testing.assert_array_equal(support, expected)
                seen[q] += 1
            both = mask & (drugs[:, None] == targets[None, :])
            np.testing.assert_array_equal(seen, both if kind == "cold_both" else mask)

    def test_all_interventions_and_seeds(self):
        args = panel()
        kd, kt, y, mask, q = args
        intact_features = features(*args)
        for seed in SEEDS:
            outputs, fits = capture(args, "warm", seed)
            self.assertEqual(tuple(outputs), ARMS)
            self.assertEqual(len(fits), 5)
            self.assertEqual([fit.x.shape[1] for fit in fits], [112, 84, 70, 108, 112])
            for fit in fits:
                self.assertEqual(fit.options, dict(
                    max_iter=250, max_leaf_nodes=31, min_samples_leaf=30,
                    learning_rate=.065, l2_regularization=2., early_stopping=False,
                    random_state=seed,
                ))
                np.testing.assert_array_equal(fit.y, fits[0].y)
            np.testing.assert_array_equal(fits[0].q, intact_features)
            if seed == SEEDS[0]:
                episode_x = fits[0].x
            np.testing.assert_array_equal(fits[0].x, episode_x)
            for i, keep in enumerate((
                np.r_[:38, 52:80, 94:112],
                np.r_[:52, 80:94, 108:112],
                np.arange(108),
            ), start=1):
                np.testing.assert_array_equal(fits[i].x, fits[0].x[:, keep])
                np.testing.assert_array_equal(fits[i].q, intact_features[:, keep])
            domain = dict(domain=kt["domain"], pocket=kt["domain"])
            np.testing.assert_array_equal(fits[4].q, features(kd, domain, y, mask, q))
            np.testing.assert_array_equal(outputs["mean"], intact_features[:, 108])

    def test_cold_reuse(self):
        for mode, absent in (
            ("cold_drug", ("target",)),
            ("cold_target", ("drug",)),
            ("cold_both", ("drug", "target")),
        ):
            outputs, fits = capture(panel(mode), mode)
            self.assertEqual(len(fits), 5 - len(absent))
            for key in absent:
                np.testing.assert_array_equal(outputs[key], outputs["intact"])
                self.assertFalse(np.shares_memory(outputs[key], outputs["intact"]))

    def test_empty_joint_uses_training_mean(self):
        # Stable ties select the first 12 by 8 cells, all unmeasured.
        mask = np.zeros((16, 12), dtype=bool)
        mask[:12, 8:11] = True
        mask[12:15, :8] = True
        y = np.where(mask, np.arange(192).reshape(16, 12), np.nan)
        sim = np.ones((12, 12))
        args = (np.ones((16, 16)), {"domain": sim, "pocket": sim}, y, mask,
                (np.array([15]), np.array([11])))
        np.testing.assert_array_equal(features(*args)[0, 108:], [np.nan, 0, 0, np.nan])
        outputs, _ = capture(args, "cold_both")
        np.testing.assert_array_equal(outputs["mean"], [y[mask].mean()])

    def test_synthetic_cpu_smoke(self):
        # Only this test invokes the actual estimator. No panel data are loaded.
        forecasts = fit_predict(*panel(), "warm")
        self.assertEqual(forecasts.shape, (3,))
        self.assertTrue(np.isfinite(forecasts).all())


if __name__ == "__main__":
    unittest.main()
