"""Small label-free checks. Run once per RDKit environment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ligand_rebuild import FIELDS, kernels
import prepare_conformers as pc


class MolecularFeatures(unittest.TestCase):
    def test_kernel_order_and_self_similarity(self):
        drugs = ["CCO", "CCN", "c1ccccc1"]
        x, y = kernels(drugs), kernels(drugs[::-1])
        self.assertEqual(set(x), set(FIELDS))
        for name, a in x.items():
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_allclose(a.diagonal(), 1., atol=1e-6)
            np.testing.assert_array_equal(a, a.T)
            np.testing.assert_allclose(a, y[name][::-1, ::-1], atol=1e-6)

    def test_graph_retained_when_no_geometry(self):
        with TemporaryDirectory() as tmp:
            first = pc.prepare_ligand("CCO.O", tmp)
            self.assertEqual(first["status"], "excluded_disconnected")
            self.assertEqual(first, pc.prepare_ligand("O.CCO", tmp))
            path = pc.cache_path(first["canonical_smiles"], tmp)
            arrays, _ = pc._read_archive(path, first["canonical_smiles"])
            self.assertEqual(arrays["atoms"].shape, (4, 78))
            self.assertEqual(arrays["distances"].shape, (0, 0, 2))
            self.assertEqual(len(list(Path(tmp).glob("*.npz"))), 1)
            with self.assertRaises(ValueError):
                pc._read_archive(path, "CCN")
            arrays["edges"][0, 0] = -1
            with self.assertRaises(ValueError):
                pc._validate_tensors(arrays, first)

    def test_3d_conformer(self):
        with TemporaryDirectory() as tmp:
            meta = pc.prepare_ligand("Nc1ccc(O)cc1", tmp)
            self.assertEqual(meta["status"], "calculated")
            self.assertGreater(meta["num_triples"], 0)
            self.assertGreater(meta["retained"], 0)
            s = meta["canonical_smiles"]
            arrays, _ = pc._read_archive(pc.cache_path(s, tmp), s)
            self.assertEqual(arrays["distances"].shape,
                             (meta["num_triples"], meta["retained"], 2))
            self.assertTrue(np.all(arrays["distances"] > 0))


if __name__ == "__main__":
    unittest.main()
