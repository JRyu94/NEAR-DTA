"""Exercise the new input path without weights, network access or study responses."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import assemble_study as study
import run_panel
from fetch_inputs import resources
from protein_rebuild import kernels
from transfer_target_features import ANCHORS


class ReconstructionTest(unittest.TestCase):
    def test_download_plans(self):
        for panel in study.CHECKS:
            plan = list(resources("panels", [panel]))
            self.assertIn("kiba_proteins", {r["id"] for _, _, r in plan})
            self.assertTrue(all(r["dataset"] != "bindingdb_kd" for _, _, r in plan))
            pdb = list(resources("structures", [panel]))
            names = [x[0] for x in pdb]
            self.assertIn("structures/1ATP.pdb", names)
            self.assertEqual(len(names), len(set(names)))
            for _, _, row in pdb:
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")

    def test_plan_keeps_evaluation_separate(self):
        for panel in study.CHECKS:
            plan = list(run_panel.commands(Path("work"), panel, "python3.12", "cpu"))
            self.assertEqual(sum(s == "precursor" for s, _ in plan), int(panel == "kiba"))
            self.assertEqual(sum(s == "check" for s, _ in plan), 4)
            fits = [cmd[-1] for stage, cmd in plan if stage == "fit"]
            scores = [cmd[-2] for stage, cmd in plan if stage == "score"]
            self.assertEqual(len(set(fits)), 12)
            self.assertEqual(fits, scores)
            for stage, cmd in plan:
                self.assertEqual(any("evaluation" in Path(v).parts for v in cmd), stage == "score")

    def test_target_features(self):
        rng = np.random.default_rng(41)
        names = list(ANCHORS) + ["proxy"]
        roster = dict(targets=np.array(names), sequences=np.array(["ACDEFGHIKLMNPQRSTVWY"]*4))
        seq = dict(zip(names, roster["sequences"].tolist()))
        emb = {k: rng.normal(size=(20, 1280)).astype("f") for k in names}
        core = {k: np.arange(4, 10) for k in ANCHORS}
        coords = {k: np.eye(3)[i] for i,k in enumerate(ANCHORS)}
        coords["proxy"] = core["proxy"] = None
        maps = seq, core, coords, emb
        for k in ANCHORS:
            for m in maps:
                m["anchor:" + k] = m[k]
        for panel in study.CHECKS:
            parts = kernels(roster, maps, panel)
            self.assertEqual(set(parts), study.PROTEIN_FIELDS)
            self.assertEqual(parts["extra_target"].dtype, np.float32)
            for value in parts.values():
                self.assertEqual(value.shape, (4, 4))
                self.assertTrue(np.isfinite(value).all())
                np.testing.assert_allclose(value, value.T, atol=1e-6)
        with self.assertRaises(ValueError):
            kernels(dict(roster, targets=roster["targets"][::-1]), maps, "kiba")

    def test_new_values_keep_their_own_identity(self):
        roster = dict(targets=np.array(["a", "b"]), drugs=np.array(["D"]))
        roles = {m: dict(valid_d=np.array([0]), test_d=np.array([0]),
                         valid_t=np.array([0]), test_t=np.array([1])) for m in study.MODES}
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            hashes = {}
            for field in study.PROTEIN_FIELDS:
                arrays = {field: np.eye(2)}
                study.save(cache / f"{field}.npz", **arrays)
                hashes[field] = study.digest(arrays)
            info = dict(panel="kiba", roster_digest=study.digest(roster),
                        parts=hashes, protein_manifest_sha256="abc")
            (cache / "proteins.json").write_text(json.dumps(info))
            for mode in study.MODES:
                values = dict(test=np.array([1.]), valid=np.array([2.]))
                study.save(cache / f"{mode}.npz", **values)
                run = dict(mode=mode, roster_digest=study.digest(roster),
                           role_digest=study.digest(roles[mode]), protein_manifest_sha256="abc",
                           prediction_digest=study.digest(values))
                (cache / f"{mode}.precursor.json").write_text(json.dumps(run))
            names = set(study.MODES).union(hashes)
            with patch.dict(study.CHECKS, kiba={"parts": dict.fromkeys(names, "historical")}):
                parts = study.load_rebuilt("kiba", cache, roster, roles)
                self.assertEqual(set(parts), names)
                with self.assertRaises(ValueError):
                    study.read(cache / "warm.npz", "historical")
                roles["cold_target"]["test_t"][0] = 0
                with self.assertRaises(ValueError):
                    study.load_rebuilt("kiba", cache, roster, roles)
                roles["cold_target"]["test_t"][0] = 1
                np.savez(cache / "warm.npz", test_y=np.ones(1))
                with self.assertRaises(ValueError):
                    study.load_rebuilt("kiba", cache, roster, roles)


if __name__ == "__main__":
    unittest.main()
