"""Rebuild residue tensors directly from 1ATP and sequence-matched AFDB PDBs."""
from pathlib import Path

import numpy as np
from Bio import Align, PDB
from Bio.Align import substitution_matrices
from Bio.PDB.vectors import calc_dihedral


AA = "ACDEFGHIKLMNPQRSTVWY"
# Residue mass, pKa, pKb, side-chain pK, pI and hydrophobicity at pH 2 and 7.
# Rescale each row separately across the 20 residues in AA order.
PROP = np.array([
    [71.08, 103.15, 115.09, 129.12, 147.18, 57.05, 137.14, 113.16, 128.18, 113.16, 131.2, 114.11, 97.12, 128.13, 156.19, 87.08, 101.11, 99.13, 186.22, 163.18],
    [2.34, 1.96, 1.88, 2.19, 1.83, 2.34, 1.82, 2.36, 2.18, 2.36, 2.28, 2.02, 1.99, 2.17, 2.17, 2.21, 2.09, 2.32, 2.83, 2.32],
    [9.69, 10.28, 9.6, 9.67, 9.13, 9.6, 9.17, 9.6, 8.95, 9.6, 9.21, 8.8, 10.6, 9.13, 9.04, 9.15, 9.1, 9.62, 9.39, 9.62],
    [0, 8.18, 3.65, 4.25, 0, 0, 6, 0, 10.53, 0, 0, 0, 0, 0, 12.48, 0, 0, 0, 0, 0],
    [6, 5.07, 2.77, 3.22, 5.48, 5.97, 7.59, 6.02, 9.74, 5.98, 5.74, 5.41, 6.3, 5.65, 10.76, 5.68, 5.6, 5.96, 5.89, 5.96],
    [47, 52, -18, 8, 92, 0, -42, 100, -37, 100, 74, -41, -46, -18, -26, -7, 13, 79, 84, 49],
    [41, 49, -55, -31, 100, 0, 8, 99, -23, 97, 74, -28, -46, -10, -14, -5, 13, 76, 97, 63],
], dtype=np.float64)
PROP = ((PROP - PROP.min(axis=1, keepdims=True)) / (np.ptp(PROP, axis=1, keepdims=True) + 1e-12)).T
GROUPS = ("AILMV", "FWY", "CNQST", "DE", "HKR")
CHARGE = {"D": -1., "E": -1., "K": 1., "R": 1., "H": .1}


AA3 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    "TPO": "T", "SEP": "S", "PTR": "Y",
}

PKA_GATEKEEPER_RESNUM = 120
PKA_DFG_PHE_RESNUM = 185


def chain_context(path: Path, chain_id: str | None = None):
    structure = PDB.PDBParser(QUIET=True).get_structure(path.stem, str(path))
    model = structure[0]
    chain = model[chain_id] if chain_id else next(model.get_chains())
    residues = [
        residue for residue in chain
        if residue.id[0] in (" ", "H_TPO", "H_SEP", "H_PTR")
        and residue.get_resname().strip() in AA3
        and "CA" in residue
    ]
    sequence = "".join(AA3[residue.get_resname().strip()] for residue in residues)
    return structure, chain, residues, sequence


def alignment_mapping(reference_sequence: str, target_sequence: str):
    aligner = Align.PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    alignment = next(iter(aligner.align(reference_sequence, target_sequence)), None)
    if alignment is None:
        raise ValueError("No kinase alignment")
    mapping = {}
    identical = 0
    for (r0, r1), (t0, t1) in zip(alignment.aligned[0], alignment.aligned[1]):
        length = min(r1 - r0, t1 - t0)
        for offset in range(length):
            r_index, t_index = int(r0 + offset), int(t0 + offset)
            mapping[r_index] = t_index
            identical += reference_sequence[r_index] == target_sequence[t_index]
    identity = identical / len(mapping) if mapping else 0.0
    return mapping, identity, float(alignment.score)


def fit_reference_to_target(reference_atoms, target_atoms, trim: float = 3.5):
    """Robustly align a conserved kinase core despite mobile loops and tails."""
    n = len(reference_atoms)
    reference_coordinates = np.asarray([atom.coord for atom in reference_atoms])
    target_coordinates = np.asarray([atom.coord for atom in target_atoms])
    rng = np.random.default_rng(20260813 + n)
    best_keep = np.asarray([], dtype=int)
    best_rmsd = float("inf")
    # A small deterministic RANSAC fit prevents long activation loops from
    # dominating the initial whole-domain least-squares superposition.
    sample_size = min(8, n)
    for _ in range(512):
        sample = np.sort(rng.choice(n, size=sample_size, replace=False))
        superimposer = PDB.Superimposer()
        superimposer.set_atoms(
            [target_atoms[i] for i in sample],
            [reference_atoms[i] for i in sample],
        )
        rotation, translation = superimposer.rotran
        moved = reference_coordinates @ rotation + translation
        distances = np.linalg.norm(moved - target_coordinates, axis=1)
        keep = np.flatnonzero(distances <= trim)
        if len(keep):
            rmsd = float(np.sqrt(np.mean(np.square(distances[keep]))))
            if len(keep) > len(best_keep) or (len(keep) == len(best_keep) and rmsd < best_rmsd):
                best_keep, best_rmsd = keep, rmsd
    keep = best_keep
    rotation = np.eye(3)
    translation = np.zeros(3)
    for _ in range(4):
        if len(keep) < 40:
            break
        superimposer = PDB.Superimposer()
        superimposer.set_atoms(
            [target_atoms[i] for i in keep],
            [reference_atoms[i] for i in keep],
        )
        rotation, translation = superimposer.rotran
        moved = reference_coordinates @ rotation + translation
        distances = np.linalg.norm(moved - target_coordinates, axis=1)
        new_keep = np.flatnonzero(distances <= trim)
        if len(new_keep) == len(keep):
            break
        keep = new_keep
    if len(keep) < 40:
        raise ValueError(f"only {len(keep)} aligned CA atoms after trimming")
    moved = reference_coordinates[keep] @ rotation + translation
    fixed = target_coordinates[keep]
    rmsd = float(np.sqrt(np.mean(np.sum(np.square(moved - fixed), axis=1))))
    return rotation, translation, keep, rmsd


def heavy_atom_coordinates(residue) -> np.ndarray:
    return np.asarray(
        [atom.coord for atom in residue if atom.element != "H"], dtype=np.float32
    )


def template(path):
    _, chain, residues, sequence = chain_context(Path(path), "E")
    atp = next(r for r in chain if r.resname == "ATP" and r.id[0] != " ")
    return residues, sequence, heavy_atom_coordinates(atp)


def _angle(*atoms):
    return float(calc_dihedral(*(atom.get_vector() for atom in atoms)))


def _scalars(chain, residues, selected, center):
    # Missing angles were set to zero before taking both sine and cosine.
    phi_psi = {r.id: (p or 0., q or 0.) for pep in PDB.PPBuilder().build_peptides(chain)
               for r, (p, q) in zip(pep, pep.get_phi_psi_list())}
    records = []
    for i in selected:
        residue = residues[i]
        aa = AA3[residue.resname]
        number = AA.index(aa)
        distance = float(np.linalg.norm(residue["CA"].coord - center))
        omega = chi = 0.
        if i and "C" in residues[i-1] and "N" in residue:
            omega = _angle(residues[i-1]["CA"], residues[i-1]["C"], residue["N"], residue["CA"])
        if "N" in residue and "CB" in residue:
            atom = next((residue[a] for a in ("CG","CG1","OG","OG1","SG") if a in residue), None)
            if atom is not None:
                chi = _angle(residue["N"], residue["CA"], residue["CB"], atom)
        angles = np.array([*phi_psi.get(residue.id, (0.,0.)), omega, chi], dtype=np.float32)
        charge = CHARGE.get(aa, 0.)
        records.append([*np.eye(21)[number], *(aa in group for group in GROUPS), *PROP[number],
                        *(np.exp(-.5 * (distance-c)**2) for c in (3,6,9,12,15)),
                        *np.sin(angles), *np.cos(angles), charge, charge/max(distance,1e-6)])
    scalar = np.asarray(records, dtype=np.float32)
    if scalar.shape != (len(selected), 48) or not np.isfinite(scalar).all():
        raise ValueError("Invalid pocket scalar features")
    return scalar


def pocket(path, sequence, reference):
    """Require a full, ordered C-alpha match before transferring any coordinates."""
    ref_res, ref_seq, ligand = reference
    _, chain, residues, observed = chain_context(Path(path), "A")
    if observed != sequence or any(r.id[0] != " " for r in residues):
        raise ValueError("AlphaFold C-alpha sequence disagrees with the requested protein")
    if any(r.id[2] != " " for r in residues) or len({r.id[1] for r in residues}) != len(sequence):
        raise ValueError("Ambiguous residue numbering")
    mapping, identity, _ = alignment_mapping(ref_seq, sequence)
    if len(mapping) < 120 or identity < .22:
        raise ValueError("Insufficient aligned residues or identity")
    rot, shift, _, _ = fit_reference_to_target(
        [ref_res[i]["CA"] for i in mapping], [residues[j]["CA"] for j in mapping.values()])
    atp = ligand @ rot + shift
    heavy = [heavy_atom_coordinates(r) for r in residues]
    distances = np.array([np.min(np.linalg.norm(x[:,None,:] - atp[None,:,:], axis=2)) for x in heavy])
    positions = {r.id[1]: i for i,r in enumerate(ref_res)}
    try:
        landmarks = (PKA_GATEKEEPER_RESNUM, PKA_DFG_PHE_RESNUM)
        back = np.mean([heavy[mapping[positions[n]]].mean(axis=0) for n in landmarks], axis=0)
    except KeyError as exc:
        raise ValueError("Unaligned reference landmark") from exc
    core, shell = distances <= 6., distances <= 10.
    extension = np.array([np.min(np.linalg.norm(x - back, axis=1)) <= 8. for x in heavy])
    if core.sum() < 8 or shell.sum() < 20 or extension.sum() < 5:
        raise ValueError("Implausible ATP, shell or extension coverage")
    indices = np.flatnonzero(shell | extension)
    regions = np.where(core[indices], 0, np.where(extension[indices], 1, 2))
    atoms = [residues[i]["CA"] for i in indices]
    ca = np.array([a.coord for a in atoms], dtype=np.float32)
    confidence = np.array([a.bfactor / 100. for a in atoms], dtype=np.float32)
    if not np.isfinite(ca).all() or not np.all((0 <= confidence) & (confidence <= 1)):
        raise ValueError("Invalid coordinates or confidence")
    return dict(index=indices, residue_index=indices, region=regions.astype(np.int64),
                ca=ca, confidence=confidence, scalar=_scalars(chain, residues, indices, atp.mean(0)))
