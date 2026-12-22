"""Check and assemble private study kernels and geometry predictions in roster order."""
import argparse
import json
from pathlib import Path

import numpy as np

from study_io import CHECKS, digest, read, save
from partitions import MODES


def collect(panel, directory, roster, roles):
    """Check private study caches and detach numeric fields from source identities."""
    def load(name):
        with np.load(directory / (name + ".npz"), allow_pickle=False) as f:
            for key in ("drugs", "targets"):
                if key in f.files:
                    np.testing.assert_array_equal(f[key], roster[key])
            return dict(f)

    extra = load("extra")
    shared = dict(extra_ligand=extra["ligand"], extra_target=extra["target"])
    parts = {}
    if panel == "kiba":
        shared.update(kd=load("drug")["kernel"], geometry=load("geometry")["geometry"])
        target, ligand = load("target"), load("ligand")
        shared.update(domain=target["domain"], pocket=target["pocket"])
        for mode in MODES:
            parts[mode] = {}
            for role in ("valid", "test"):
                src = load(mode + "_" + role)
                if set(src) != {"drug","target","prediction"}:
                    raise ValueError("Predecessor must contain only IDs and predictions")
                for axis, key in (("d", "drug"), ("t", "target")):
                    indices = roles[mode][role + "_" + axis]
                    np.testing.assert_array_equal(src[key], roster[key + "s"][indices])
                parts[mode][role] = src["prediction"]
    else:
        ligand = load("panel")
        shared.update({k: ligand[k] for k in ("geometry", "domain", "pocket", "kd")})
    shared.update({k: ligand[k] for k in ("circular","topology","pharmacophore")})
    parts.update({k: {k: a} for k, a in shared.items()})
    return parts


PROTEIN_FIELDS = {"domain", "pocket", "geometry", "extra_target"}


def predictions(cache, mode, roles, roster_hash, manifest_hash):
    """Bind predictions to a specific roster, role order and protein preparation."""
    info = json.loads((cache / f"{mode}.precursor.json").read_bytes())
    if (info["mode"] != mode or info["roster_digest"] != roster_hash
            or info["role_digest"] != digest(roles)
            or info["protein_manifest_sha256"] != manifest_hash):
        raise ValueError(f"{mode} precursor has incompatible inputs")
    values = read(cache / f"{mode}.npz", info["prediction_digest"])
    if set(values) != {"valid", "test"}:
        raise ValueError("Precursor output must contain only valid and test predictions")
    for name, vector in values.items():
        if (vector.shape != roles[f"{name}_d"].shape or vector.dtype.kind != "f"
                or not np.isfinite(vector).all()):
            raise ValueError(f"Invalid {mode} {name} predictions")
    return values


def load_rebuilt(panel, cache, roster, roles):
    """Accept new numerical outputs only under their own producer checks."""
    hashes = CHECKS[panel]["parts"]
    identity = digest(roster)
    info = json.loads((cache / "proteins.json").read_bytes())
    if (info["panel"] != panel or info["roster_digest"] != identity
            or set(info["parts"]) != PROTEIN_FIELDS):
        raise ValueError("Protein manifest does not match panel")
    parts = {}
    for name, reference in hashes.items():
        if name == "chem":
            continue
        if name in MODES:
            parts[name] = predictions(cache, name, roles[name], identity, info["protein_manifest_sha256"])
            continue
        # 2D chemistry must match exactly. ESM and training may vary by device.
        protein = name in PROTEIN_FIELDS
        expected = info["parts"][name] if protein else reference
        item = read(cache / f"{name}.npz", expected)
        n = len(roster["targets" if protein else "drugs"])
        if (set(item) != {name} or item[name].shape != (n, n) or item[name].dtype.kind != "f"
                or not np.isfinite(item[name]).all() or not np.allclose(item[name], item[name].T)):
            raise ValueError(f"Invalid kernel {name}")
        parts[name] = item
    return parts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("davis", "kiba", "metz"))
    p.add_argument("prepared", type=Path, help="Output of prepare_panel.py, original cohort")
    p.add_argument("cache", type=Path, help="Directory of study-derived numeric files")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--rebuilt", action="store_true",
                        help="Use local protein and KIBA training receipts. Report reference differences.")
    source.add_argument("--from-archive", type=Path, help="Create a fresh numeric cache from private inputs")
    args = p.parse_args()
    checks = CHECKS[args.panel]
    roster = read(args.prepared/"roster.npz", checks["roster"])
    roles = {m: read(args.prepared/m/"roles.npz", checks["roles"][m]) for m in MODES}
    expected = {k:v for k,v in checks["parts"].items() if k != "chem"}
    report = args.prepared / "assembly.json"
    outputs = ["features.npz"] + (["kiba.npz"] if args.panel == "kiba" else [])
    if report.exists() or any((args.prepared / m / f).exists() for m in MODES for f in outputs):
        raise FileExistsError("Use a fresh prepared panel. Existing fits will not be replaced.")
    if args.from_archive:
        parts = collect(args.panel, args.from_archive, roster, roles)
        if {k: digest(v) for k,v in parts.items()} != expected:
            raise ValueError("Unrecognized study kernels or precursor vectors")
        args.cache.mkdir(parents=True, exist_ok=False)
        for k, arrays in parts.items():
            save(args.cache/(k+".npz"), **arrays)
    if args.rebuilt:
        parts = load_rebuilt(args.panel, args.cache, roster, roles)
    else:
        parts = {k: read(args.cache/(k+".npz"), h) for k,h in expected.items()}
    if args.panel == "kiba":
        from build_features import fingerprints
        parts["chem"] = fingerprints(roster["drugs"].tolist())
        if digest(parts["chem"]) != checks["parts"]["chem"]:
            raise ValueError("Recomputed KIBA fingerprints differ from the archived features")
    actual = {k: digest(arrays) for k, arrays in parts.items()}
    differences = sorted(k for k, v in actual.items() if v != checks["parts"][k])
    if differences:
        print("New calculation. Historical content differs for:", ", ".join(differences))
    features = {k: v[k] for k,v in parts.items() if k not in (*MODES, "chem")}
    for mode in MODES:
        dest = args.prepared/mode
        if args.panel == "kiba":
            z = {k: roles[mode][k] for k in ("valid_d", "valid_t", "test_d", "test_t")}
            if mode in ("warm", "cold_drug"):
                z.update(parts["chem"])
            save(dest/"kiba.npz", **parts[mode], **z)
        save(dest/"features.npz", **roster, **features)
        print(args.panel, mode, "assembled")
    with report.open("x", encoding="utf-8") as f:
        json.dump(dict(panel=args.panel, rebuilt=args.rebuilt, roster_digest=digest(roster),
                       roles=checks["roles"], parts=actual, differs_from_reference=differences),
                  f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
