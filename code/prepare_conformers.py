"""Build the KIBA precursor's 2D graph and 3D pharmacophore input tensors.

Uses the original ordered chemical roster. No split membership, target or
response is provided to the conformer generation algorithm. Failed 3D
eligibility or embedding leaves the 2D graph intact.
"""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np


FAMILIES = ("Acceptor", "Aromatic", "Donor", "NegIonizable", "PosIonizable")
ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53, 3, 11, 12, 13, 19,
            20, 26, 27, 28, 29, 30, 33, 47, 48, 50, 78, 80)
HYBRIDIZATIONS = ("S", "SP", "SP2", "SP3", "SP3D", "SP3D2")
TENSOR_FIELDS = ("atoms", "edges", "bonds", "membership", "family", "triples", "distances")
BUILDER_SHA256 = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _onehot(value, categories):
    return [float(value == candidate) for candidate in categories] + [float(value not in categories)]


@lru_cache(maxsize=8192)
def canonical_smiles(smiles):
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles)
    if not molecule or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid or empty ligand SMILES: {smiles!r}")
    return Chem.MolToSmiles(molecule, isomericSmiles=True)


def _graph(molecule):
    atoms = []
    for atom in molecule.GetAtoms():
        cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
        row = (
            _onehot(atom.GetAtomicNum(), ELEMENTS)
            + _onehot(atom.GetDegree(), range(6))
            + _onehot(atom.GetTotalNumHs(), range(5))
            + _onehot(atom.GetFormalCharge(), range(-3, 4))
            + _onehot(str(atom.GetHybridization()), HYBRIDIZATIONS)
            + _onehot(cip, ("", "R", "S", "r", "s"))
            + _onehot(atom.GetTotalValence(), range(7))
            + [atom.GetIsAromatic(), atom.IsInRing(), atom.GetNumRadicalElectrons() / 4.,
               atom.GetMass() / 200., bool(atom.GetIsotope())]
        )
        atoms.append(row)
    edges, bonds = [], []
    for bond in molecule.GetBonds():
        row = (_onehot(str(bond.GetBondType()), ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"))
               + _onehot(str(bond.GetStereo()), ("STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"))
               + [bond.GetIsConjugated(), bond.IsInRing()])
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(a, b), (b, a)])
        bonds.extend([row, row])
    return dict(atoms=np.asarray(atoms, dtype=np.float32).reshape(-1, 78),
                edges=np.asarray(edges, dtype=np.int64).reshape(-1, 2).T.copy(),
                bonds=np.asarray(bonds, dtype=np.float32).reshape(-1, 12))


@lru_cache(maxsize=1)
def _feature_factory():
    from rdkit import RDConfig
    from rdkit.Chem import ChemicalFeatures

    path = Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"
    return ChemicalFeatures.BuildFeatureFactory(str(path)), hashlib.sha256(path.read_bytes()).hexdigest()


def _geometry(molecule, smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    empty = dict(membership=np.empty((0, molecule.GetNumAtoms()), np.float32),
                 family=np.empty(0, np.int64), triples=np.empty((0, 3), np.int64),
                 distances=np.empty((0, 0, 2), np.float32))
    seed_hex = hashlib.sha256(("joint-geometry-embed-v1|" + smiles).encode()).hexdigest()[:8]
    stats = dict(seed=1 + int(seed_hex, 16) % 2147483646, embedded=0, converged=0, retained=0)
    if len(Chem.GetMolFrags(molecule)) != 1:
        return empty, dict(stats, status="excluded_disconnected")
    stereo_types = {Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double}
    if any(s.type in stereo_types and s.specified != Chem.StereoSpecified.Specified
           for s in Chem.FindPotentialStereo(molecule)):
        return empty, dict(stats, status="excluded_unassigned_stereo")
    factory, _ = _feature_factory()
    features = sorted({(f.GetFamily(), tuple(sorted(f.GetAtomIds())))
                       for f in factory.GetFeaturesForMol(molecule) if f.GetFamily() in FAMILIES})
    atom_sets = [set(indices) for _, indices in features]
    triplets = []
    for a, b, c in combinations(range(len(features)), 3):
        if atom_sets[a].isdisjoint(atom_sets[b]) and atom_sets[b].isdisjoint(atom_sets[c]) and atom_sets[a].isdisjoint(atom_sets[c]):
            triplets.extend(((b, a, c), (a, b, c), (a, c, b)))
    if not triplets:
        return empty, dict(stats, status="no_disjoint_triplets")

    protonated = Chem.AddHs(molecule)
    if not AllChem.MMFFHasAllMoleculeParams(protonated):
        return empty, dict(stats, status="no_mmff_params")
    settings = AllChem.ETKDGv3()
    settings.randomSeed = stats["seed"]
    settings.numThreads = 1
    settings.pruneRmsThresh = 0.35
    settings.timeout = 20
    ids = list(AllChem.EmbedMultipleConfs(protonated, numConfs=12, params=settings))
    stored_ids = {conf.GetId() for conf in protonated.GetConformers()}
    if any(cid not in stored_ids for cid in ids):
        return empty, dict(stats, status="invalid_embedding_conformer_id")
    stats["embedded"] = len(ids)
    if not ids:
        return empty, dict(stats, status="no_embedding")
    try:
        fits = AllChem.MMFFOptimizeMoleculeConfs(protonated, numThreads=1, maxIters=500, mmffVariant="MMFF94s")
    except ValueError as error:
        if str(error) != "Bad Conformer Id":
            raise
        return empty, dict(stats, status="invalid_mmff_conformer_id")
    converged = [(cid, energy) for cid, (status, energy) in zip(ids, fits, strict=True)
                 if status == 0 and np.isfinite(energy)]
    stats["converged"] = len(converged)
    if not converged:
        return empty, dict(stats, status="no_converged_geometry")
    minimum = min(energy for _, energy in converged)
    keep = [cid for cid, energy in converged if energy <= minimum + 10.]
    stats["retained"] = len(keep)

    xyz = np.stack([protonated.GetConformer(cid).GetPositions() for cid in keep])
    centers = np.stack([xyz[:, indices, :].mean(axis=1) for _, indices in features], axis=1)
    pair_distances = np.linalg.norm(centers[:, :, None, :] - centers[:, None, :, :], axis=-1)
    triples = np.asarray(triplets, dtype=np.int64)
    a, b, c = triples.T
    distances = np.stack((pair_distances[:, a, b].T, pair_distances[:, b, c].T), axis=-1)
    membership = np.zeros((len(features), molecule.GetNumAtoms()), dtype=np.float32)
    for feature_index, (_, indices) in enumerate(features):
        membership[feature_index, list(indices)] = 1. / len(indices)
    geometry = dict(membership=membership, family=np.array([FAMILIES.index(t) for t, _ in features], dtype=np.int64),
                    triples=triples, distances=distances.astype(np.float32))
    return geometry, dict(stats, status="calculated")


def cache_path(canonical, cache_dir):
    return Path(cache_dir) / (hashlib.sha256(canonical.encode()).hexdigest() + ".npz")


def _validate_tensors(arrays, meta):
    atoms, edges, bonds, membership, family, triples, distances = (
        arrays[k] for k in TENSOR_FIELDS)
    n, k = meta["num_atoms"], meta["num_triples"]
    if (n <= 0 or atoms.shape != (n, 78) or edges.shape != (2, len(bonds))
            or bonds.shape != (len(bonds), 12)
            or not np.array_equal(edges[:, ::2][::-1], edges[:, 1::2])
            or not np.array_equal(bonds[::2], bonds[1::2])
            or not np.all((edges >= 0) & (edges < n))):
        raise ValueError("Invalid ligand graph")
    if (membership.shape != (len(family), n) or family.shape != (meta["num_features"],)
            or not np.allclose(membership.sum(-1), 1)
            or not np.all((family >= 0) & (family < len(FAMILIES)))
            or triples.shape != (k, 3) or not np.all((triples >= 0) & (triples < len(family)))
            or distances.shape != (k, meta["retained"] if k else 0, 2)
            or (k > 0) != (meta["status"] == "calculated")):
        raise ValueError("Invalid pharmacophore geometry")
    for key, array in arrays.items():
        dtype = np.int64 if key in ("edges", "family", "triples") else np.float32
        if array.dtype != dtype or not np.isfinite(array).all():
            raise ValueError(f"Invalid ligand tensor {key}")


def _read_archive(path, canonical):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        if meta["canonical_smiles"] != canonical or meta["builder_sha256"] != BUILDER_SHA256:
            raise ValueError(f"Mismatch in ligand cache {path}; use a separate cache for a changed builder")
        arrays = {key: archive[key] for key in TENSOR_FIELDS}
    _validate_tensors(arrays, meta)
    return arrays, meta


def prepare_ligand(smiles, cache_dir):
    """Generate or validate one molecule; safe to resume interrupted preparation."""
    from rdkit import Chem, rdBase

    canonical = canonical_smiles(smiles)
    path = cache_path(canonical, cache_dir)
    _, feature_sha = _feature_factory()
    if path.exists():
        _, meta = _read_archive(path, canonical)
        if meta["rdkit_version"] != rdBase.rdkitVersion or meta["fdef_sha256"] != feature_sha:
            raise ValueError(f"Inconsistent ligand producer in {path}")
        return meta
    mol = Chem.MolFromSmiles(canonical)
    arrays = _graph(mol)
    geometry, stats = _geometry(mol, canonical)
    arrays.update(geometry)
    meta = dict(stats, canonical_smiles=canonical, builder_sha256=BUILDER_SHA256,
                rdkit_version=rdBase.rdkitVersion, fdef_sha256=feature_sha,
                num_atoms=mol.GetNumAtoms(), num_features=len(arrays["family"]), num_triples=len(arrays["triples"]))
    _validate_tensors(arrays, meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", suffix=".npz", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            np.savez_compressed(tmp, **arrays, metadata=json.dumps(meta, sort_keys=True))
        except BaseException:
            tmp.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return meta


def load_cached_ligand(canonical, cache_dir):
    """Read precomputed arrays by their producer's canonical SMILES; no RDKit needed."""
    import torch

    arrays, _ = _read_archive(cache_path(canonical, cache_dir), canonical)
    return {key: torch.from_numpy(array) for key, array in arrays.items()}


def _prepare_job(job):
    return prepare_ligand(*job)


def main():
    import time
    from rdkit import rdBase
    from study_io import CHECKS, read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="KIBA directory from prepare_panel.py")
    parser.add_argument("cache_dir", type=Path, help="Local directory for per-molecule .npz files")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    start = time.monotonic()
    mols = read(args.prepared / "roster.npz", CHECKS["kiba"]["roster"])["drugs"].tolist()
    if any(canonical_smiles(s) != s for s in mols):
        raise ValueError("Ligand canonicalization differs from the approved KIBA roster")
    jobs = [(m, args.cache_dir) for m in mols]
    if args.workers == 1:
        metadata = list(map(_prepare_job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            metadata = list(pool.map(_prepare_job, jobs, chunksize=1))
    print(json.dumps(dict(count=len(metadata), status=dict(Counter(m["status"] for m in metadata)),
                          rdkit=rdBase.rdkitVersion, fdef_sha256=_feature_factory()[1],
                          builder_sha256=BUILDER_SHA256, elapsed_seconds=round(time.monotonic() - start, 3))))


if __name__ == "__main__":
    main()
