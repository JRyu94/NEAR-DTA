"""Build four protein kernels in the pinned roster order, without affinity labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import Bio
import numpy as np

from build_features import protein_features
from study_io import CHECKS, digest, read, save

FIELDS = ("domain", "pocket", "geometry", "extra_target")


def kernels(roster, maps, panel):
    sequences, cores, coords, embeddings = maps
    targets = roster["targets"].tolist()
    if [k for k in sequences if not k.startswith("anchor:")] != targets:
        raise ValueError("Protein order differs from the study roster")
    if [sequences[k] for k in targets] != roster["sequences"].tolist():
        raise ValueError("Sequences differ from the study roster")
    return protein_features(sequences, cores, coords, embeddings, kiba=panel == "kiba")


def rebuild(panel, prepared, proteins, cache):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protein"))
    from prepare_sources import load_maps

    if (cache / "proteins.json").exists() or any((cache / f"{k}.npz").exists() for k in FIELDS):
        raise FileExistsError("Use a fresh destination for the four protein matrices")
    roster = read(prepared / "roster.npz", CHECKS[panel]["roster"])
    identity = sha256((proteins / "manifest.json").read_bytes()).hexdigest()
    maps = load_maps(proteins, roster)
    values = kernels(roster, maps, panel)
    parts = {}
    for name in FIELDS:
        matrix = values[name]
        n = len(roster["targets"])
        if (matrix.shape != (n, n) or not np.isfinite(matrix).all()
                or not np.allclose(matrix, matrix.T, atol=1e-6)):
            raise ValueError(f"Invalid {name} kernel")
        parts[name] = digest({name: matrix})
    if sha256((proteins / "manifest.json").read_bytes()).hexdigest() != identity:
        raise ValueError("Protein manifest changed during kernel generation")
    cache.mkdir(parents=True, exist_ok=True)
    for name, checksum in parts.items():
        path = cache / f"{name}.npz"
        save(path, **{name: values[name]})
        read(path, checksum)
    report = dict(panel=panel, roster_digest=digest(roster), parts=parts,
                  protein_manifest_sha256=identity, numpy=np.__version__, biopython=Bio.__version__,
                  matches_reference={k: v == CHECKS[panel]["parts"][k] for k, v in parts.items()})
    with (cache / "proteins.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(panel, "protein matrices written. Exact historical matches:", report["matches_reference"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=CHECKS)
    cli.add_argument("prepared", type=Path)
    cli.add_argument("proteins", type=Path)
    cli.add_argument("cache", type=Path)
    args = cli.parse_args()
    rebuild(args.panel, args.prepared, args.proteins, args.cache)


if __name__ == "__main__":
    main()
