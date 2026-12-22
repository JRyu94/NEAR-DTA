"""CPU smoke test with synthetic labels, sequences and pocket coordinates."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import kiba_precursor as kp
from assemble_study import predictions


class GeometryTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        self.roster = dict(drugs=np.array(["NCCc1ccc(O)cc1", "CCO", "CCN", "c1ccccc1"]),
                           targets=np.array(["alpha", "beta"]),
                           sequences=np.array(["AKGLY", "LLHV"]))
        self.roles = dict(train_d=np.array([0, 1, 2, 3]), train_t=np.array([0, 1, 1, 0]),
                          train_y=np.array([8., 10., 11., 9.]),
                          valid_d=np.array([0, 2]), valid_t=np.array([1, 0]),
                          valid_y=np.array([10.5, 11.2]), test_d=np.array([3, 1]),
                          test_t=np.array([1, 0]))

    def test_role_guard(self):
        with self.assertRaises(ValueError):
            kp.make_rows(self.roster, dict(self.roles, test_y=np.ones(2)))
        with self.assertRaises(ValueError):
            kp.make_rows(self.roster, dict(self.roles, test_d=self.roles["valid_d"],
                                          test_t=self.roles["valid_t"]))
        rows = kp.make_rows(self.roster, self.roles)
        self.assertEqual(rows["test"], [("c1ccccc1", "beta"), ("CCO", "alpha")])

    def test_tiny_fit(self):
        rng = np.random.default_rng(42)
        with TemporaryDirectory() as d:
            root = Path(d)
            out = root / "prediction"
            manifest = dict(panel="kiba", targets=dict(alpha="alpha.npz", beta="beta.npz"))
            np.savez(root / "alpha.npz", sequence="AKGLY", tokens=rng.normal(size=(5, 1280)),
                     scalar=rng.normal(size=(3, 48)), ca=rng.normal(size=(3, 3)),
                     region=np.array([1, 0, 2]), confidence=np.array([0.8, 0.92, 0.75]),
                     residue_index=np.array([3, 1, 0]))
            np.savez(root / "beta.npz", sequence="LLHV", tokens=rng.normal(size=(4, 1280)))
            manifest["sha256"] = {f: sha256((root / f).read_bytes()).hexdigest()
                                  for f in manifest["targets"].values()}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            args = ("warm", self.roster, self.roles, root, root / "ligands", out,
                    torch.device("cpu"), dict(kp.CONFIG, epochs=2, warmup_epochs=1))
            kp.run_mode(*args)
            parsed = predictions(out, "warm", self.roles, kp.study.digest(self.roster),
                                 sha256((root / "manifest.json").read_bytes()).hexdigest())
            self.assertEqual(set(parsed), {"valid", "test"})
            with self.assertRaises(ValueError):
                predictions(out, "warm", self.roles, kp.study.digest(self.roster), "wrong")
            with self.assertRaises(FileExistsError):
                kp.run_mode(*args)
            with np.load(out / "warm.npz", allow_pickle=False) as f:
                vectors = dict(f)
            info = json.loads((out / "warm.precursor.json").read_bytes())
            self.assertEqual(info["parameters"], 1053775)
            self.assertEqual(info["pockets"], 1)
            self.assertEqual(info["targets"], 2)
            self.assertIn(info["best_epoch"], [1, 2])
            self.assertEqual(info["role_digest"], kp.study.digest(self.roles))
            self.assertEqual(info["roster_digest"], kp.study.digest(self.roster))
            self.assertEqual(info["prediction_digest"], kp.study.digest(vectors))
            self.assertEqual(info["protein_manifest_sha256"],
                             sha256((root / "manifest.json").read_bytes()).hexdigest())
            self.assertEqual(set(vectors), {"valid", "test"})
            for vector in vectors.values():
                self.assertEqual(vector.shape, (2,))
                self.assertEqual(vector.dtype, np.float64)
                self.assertTrue(np.isfinite(vector).all())


if __name__ == "__main__":
    unittest.main()
