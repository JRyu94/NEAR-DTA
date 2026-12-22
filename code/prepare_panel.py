"""Prepare private role archives and scoring labels without running a model."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import io
import json
import lzma
import math
from pathlib import Path

import numpy as np

import partitions as part
from verify_inputs import MANIFEST, verify


def files_for(dataset, root, manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = {r["id"]: r for r in csv.DictReader(stream)}
    names = part.NEEDED[dataset]
    if dataset == "davis":
        names += ("davis_Y", "davis_ligands_can")
    sources = {}
    for name in names:
        path = (root / rows[name]["relative_path"]).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("Source outside the private directory")
        verify(path, rows[name])
        sources[name] = path
    return sources


def responses(dataset, files):
    """Return one native score per original source row, before canonical pooling."""
    if dataset == "davis":
        raw = files["davis_Y"].read_bytes()
        if sha256(raw).hexdigest() != "9855c4f234ec6dd18295b0e0cd6ee54214cafa908c6eb1d447b47d454fc0294a":
            raise ValueError("Unknown Davis response file")
        # The pinned protocol-2 distribution has a 150-byte prefix and a
        # seven-byte trailer. Read only the float payload, never load a pickle.
        nm = np.frombuffer(raw, dtype="<f8", count=68*442, offset=150).reshape(68, 442)
        if not np.isfinite(nm).all() or nm.min() <= 0:
            raise ValueError("Invalid Davis matrix")
        pkd = 9. - np.log10(nm)
        cids = list(json.loads(files["davis_ligands_can"].read_bytes()))
        with files["davis_drugs_curated"].open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if cids[int(row["Drug_Index"])] != row["CID"]:
                    raise ValueError("Compound identity mismatch")
        with files["davis_drug_protein_affinity_curated"].open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                v = pkd[int(row["Drug_Index"]), int(row["Protein_Index"])]
                if not math.isclose(float(row["Affinity"]), v, rel_tol=0., abs_tol=2.e-7):
                    raise ValueError("Curated Davis score mismatch")
                yield float(v)
    elif dataset == "metz":
        with files["metz_pairs"].open(encoding="utf-8-sig") as f:
            for line in f:
                yield float(line.split()[4])
    elif dataset == "kiba":
        decoder = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[
            {"id": lzma.FILTER_LZMA2, "dict_size": 32 * 1024**2}])
        raw = decoder.decompress(files["kiba_table"].read_bytes()[32:], max_length=64 * 1024**2)
        if not decoder.eof or sha256(raw).hexdigest() != "8c1f66c0e6d18be332320f9888c979d0b7a518197822243e9d01174b921adaf5":
            raise ValueError("Unexpected KIBA member")
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
            yield float(row["affinity"])
    else:
        raise ValueError("Unknown panel")


def aggregate(pairs, values):
    by_pair = defaultdict(list)
    for pair, value in zip(pairs, values, strict=True):
        if not math.isfinite(value):
            raise ValueError("Nonfinite source response")
        by_pair[tuple(pair)].append(value)
    return {k: math.fsum(v) / len(v) for k, v in by_pair.items()}


def arrays(indices, scores, cohort, mode):
    fit, labels = {}, {}
    used = set()
    for role in part.ROLES:
        keys = indices[f"{cohort}__{mode}__{role}"]
        pairs = list(map(tuple, keys))
        if len(set(pairs)) != len(keys) or used.intersection(pairs):
            raise ValueError("Overlapping or repeated role pairs")
        used.update(pairs)
        fit[role+"_d"], fit[role+"_t"] = keys.T
        target = labels if role == "test" else fit
        target[role+"_y"] = np.asarray([scores[k] for k in pairs], dtype=np.float64)
    labels.update(test_d=fit["test_d"], test_t=fit["test_t"])
    return fit, labels


def save(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=part.NEEDED)
    p.add_argument("root", type=Path, help="Source paths relative to this directory")
    p.add_argument("output", type=Path, help="New private output directory for this panel")
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--cohort", choices=part.COHORTS, default="original")
    args = p.parse_args()
    files = files_for(args.dataset, args.root, args.manifest)
    indices = part.build(args.dataset, files)  # verifies both cohorts against their role digest
    rows, sequences, _ = part.source(args.dataset, files)
    drugs, targets = sorted({d for d, _ in rows}), sorted(sequences)
    scores = aggregate(indices["source_rows"], responses(args.dataset, files))
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"roster.npz", drugs=drugs, targets=targets,
         sequences=[sequences[k] for k in targets])
    record = dict(dataset=args.dataset, cohort=args.cohort, role_digest=part.EXPECTED[args.dataset],
                  cells=len(scores), sources={k: sha256(v.read_bytes()).hexdigest() for k,v in files.items()})
    for mode in part.MODES:
        fit, labels = arrays(indices, scores, args.cohort, mode)
        save(args.output/mode/"roles.npz", **fit)
        save(args.output/"evaluation"/(mode+".npz"), **labels)
        print(args.dataset, mode, *(len(fit[k+"_d"]) for k in part.ROLES))
    record["sha256"] = {p.relative_to(args.output).as_posix(): sha256(p.read_bytes()).hexdigest()
                        for p in sorted(args.output.rglob("*.npz"))}
    (args.output/"provenance.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
