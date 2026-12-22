"""Offline source checks. Pass --work to add local integration tests without downloading."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import prepare_sources as prep


def basic():
    with prep.STRUCTURES.open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(set(r["accession"] for r in rows)) == 278
    assert prep.sha(prep.STRUCTURES) == prep.STRUCTURE_SHA
    for key in prep.ANCHORS:
        row, = [r for r in rows if r["accession"] == key]
        assert set(row["panels"].split()) == set(prep.COVERAGE)
    assert prep.ambiguous(["ABL1p"], "ACG")
    assert prep.ambiguous(["name(A1V)"], "ACG")
    assert not prep.ambiguous(["name(A1V)"], "VCG")
    assert not prep.ambiguous(["MAP2K1"], "ACG")
    values = iter((1., 3., 5.))
    def infer(piece):
        return np.full((len(piece), 1280), next(values), dtype=np.float32)
    embedding = prep.embed("A" * 1900, infer)
    assert embedding.shape == (1900,1280)
    np.testing.assert_array_equal(embedding[[0,872,1000,1744,1899],0], [1.,2.,3.,4.,5.])
    print("Metadata, alias gates and ESM window tests passed")


def integration(work, real_esm):
    for panel in prep.COVERAGE:
        with np.load(work / "prepared" / panel / "roster.npz", allow_pickle=False) as roster:
            ref, plan = prep.plan(panel, work / "sources", roster)
        if panel == "davis":
            # An unresolved assay state may have the same sequence as an anchor.
            seq, row = plan["anchor:P00519"]
            assert row is not None and plan["s_" + prep.sequence_key(seq)][1] is None
        if panel == "kiba":
            source = plan
        print(panel, "mapped", sum(r is not None for seq, r in plan.values()) - 3)
    chosen = [*prep.ANCHORS, min((k for k, (s,r) in source.items() if not r),
                                key=lambda k: len(source[k][0]))]
    subset = {k: source[k] for k in chosen + ["anchor:" + a for a in prep.ANCHORS]}
    roster = dict(targets=np.array(chosen), sequences=np.array([source[k][0] for k in chosen]))
    if real_esm:
        import torch
        torch.set_num_threads(2)
        infer = prep.frozen_encoder(work / "weights")
    else:
        def infer(s):
            return np.zeros((len(s),1280), dtype=np.float32)
    with TemporaryDirectory() as temp:
        root = Path(temp) / "records"
        prep.prepare("kiba", root, work / "structures", ref, subset, infer)
        seqs, cores, desc, tokens = prep.load_maps(root, roster)
        assert list(seqs) == list(subset)
        assert len(cores["P00519"]) == 31 and cores[chosen[-1]] is None
        assert desc["P00519"].shape == (8640,) and desc[chosen[-1]] is None
        if real_esm:
            assert all(np.isfinite(t).all() and t.std() > 0 for t in tokens.values())
        doc = json.loads((root / "manifest.json").read_bytes())
        if real_esm:
            from kiba_precursor import read_protein
            for k in chosen:
                t, p = read_protein(root, doc["targets"][k], seqs[k], "cpu", doc["sha256"])
                np.testing.assert_array_equal(t.numpy(), tokens[k])
                assert (p is None) == (cores[k] is None)
        file = root / doc["targets"]["P00519"]
        with np.load(file, allow_pickle=False) as rec:
            np.testing.assert_array_equal(np.bincount(rec["region"]), [31,9,31])
            assert rec["scalar"].shape == (71,48) and np.isfinite(rec["scalar"]).all()
            np.testing.assert_array_equal(rec["index"], rec["residue_index"])
        with file.open("ab") as f:
            f.write(b"x")
        try:
            prep.load_maps(root, roster)
        except ValueError as exc:
            assert "Unverified local protein record" in str(exc)
        else:
            raise AssertionError("Changed tensor was accepted")
    print("All roster plans, anchor pockets, proxy and integrity checks passed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path)
    cli.add_argument("--real-esm", action="store_true")
    args = cli.parse_args()
    if args.real_esm and not args.work:
        cli.error("--real-esm requires --work")
    basic()
    if args.work:
        integration(args.work, args.real_esm)
