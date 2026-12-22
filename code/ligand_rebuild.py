"""Rebuild the five 2D molecular kernels from a prepare_panel.py roster.

Run in the isolated Python 3.12 environment from requirements-ligands.txt.
The roster is already canonicalized in the main environment. Preserve that
order and use the historical RDKit version for fingerprint generation.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import rdBase
import scipy

from engine.molecule_features import ligand_features
from engine.specificity_features import ligand_view
from study_io import CHECKS, digest, read, save

FIELDS = ("kd", "circular", "pharmacophore", "topology", "extra_ligand")


def kernels(smiles):
    parts = ligand_features(smiles)
    # The original producer rounded the extra view once, after combining
    # the sparse and continuous features in float64.
    parts["extra_ligand"] = ligand_view(smiles)[0].astype(np.float32)
    return parts


def rebuild(prepared, cache):
    if rdBase.rdkitVersion != "2024.03.5":
        raise RuntimeError("For 2D kernels install requirements-ligands.txt in a separate Python 3.12 environment")
    receipt = cache / "ligands.json"
    if receipt.exists() or any((cache / (k + ".npz")).exists() for k in FIELDS):
        raise FileExistsError("Use a fresh directory for the five ligand matrices")
    with np.load(prepared / "roster.npz", allow_pickle=False) as z:
        roster = dict(z)
    identity = digest(roster)
    panels = [name for name, refs in CHECKS.items() if refs["roster"] == identity]
    if len(panels) != 1:
        raise ValueError("Expected a matching study roster from prepare_panel.py")
    panel = panels[0]
    values = kernels(roster["drugs"].tolist())
    parts = {k: digest({k: values[k]}) for k in FIELDS}
    differing = [k for k in FIELDS if parts[k] != CHECKS[panel]["parts"][k]]
    if differing:
        raise ValueError(f"{panel} molecular content digest mismatch for {differing}")
    cache.mkdir(parents=True, exist_ok=True)
    for k in FIELDS:
        path = cache / (k + ".npz")
        save(path, **{k: values[k]})
        read(path, parts[k])
    metadata = dict(panel=panel, roster_digest=identity, parts=parts, rdkit=rdBase.rdkitVersion,
                    python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__)
    with receipt.open("x", encoding="utf-8") as out:
        json.dump(metadata, out, indent=2, sort_keys=True)
        out.write("\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="Directory of an ordered study roster")
    parser.add_argument("cache", type=Path, help="Local kernel directory for this panel")
    args = parser.parse_args()
    record = rebuild(args.prepared, args.cache)
    print(record["panel"], "verified all five molecular kernels")


if __name__ == "__main__":
    main()
