"""Single-pair reference forward pass for the proposed affinity architecture."""

import torch
from torch import nn


WIDTH = 128
BINS = 16
RANK = 4


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, WIDTH), nn.SiLU(), nn.Linear(WIDTH, outputs))


def joint_excess(first, second):
    """Uniform empirical E[UV] - E[U]E[V]. Axis -2 enumerates conformers."""
    return ((first - first.mean(dim=-2, keepdim=True))
            * (second - second.mean(dim=-2, keepdim=True))).mean(dim=-2)


class BondLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.epsilon = nn.Parameter(torch.zeros(()))
        self.update = mlp(WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, atoms, edges, bonds):
        source, destination = edges
        messages = (atoms[source] + bonds).relu()
        neighbors = torch.zeros_like(atoms).index_add(0, destination, messages)
        return self.norm(atoms + self.update((1 + self.epsilon) * atoms + neighbors))


class JointGeometryAffinity(nn.Module):
    """Inputs are one ligand graph, cached sequence tokens and ligand-only geometry.

    edges is directed [2, E] with both orientations. membership [F,A] averages
    the atom representations of each chemical feature, normalized by the caller.
    triples [K,3] indexes (left, center, right) among those F features.
    distances [K,C,2] gives the two arm lengths in angstroms for C retained
    conformers. For unavailable geometry pass empty triples and distances.
    """

    def __init__(self, atom_dim, bond_dim, seq_dim=1280):
        super().__init__()
        self.atom = nn.Linear(atom_dim, WIDTH)
        self.bond = nn.Linear(bond_dim, WIDTH)
        self.layers = nn.ModuleList(BondLayer() for _ in range(3))
        self.sequence = nn.Sequential(nn.LayerNorm(seq_dim), nn.Linear(seq_dim, WIDTH))
        self.slots = nn.Parameter(torch.randn(8, WIDTH) * 0.02)
        self.read_sequence = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.read_slots = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.base = mlp(3 * WIDTH, 1)
        self.family = nn.Embedding(5, WIDTH)
        self.arm = mlp(3 * WIDTH, WIDTH)
        self.preference = nn.Linear(WIDTH, RANK * BINS)
        self.arm_summary = mlp(WIDTH + BINS, WIDTH)
        self.marginal = mlp(WIDTH, 1)
        self.triplet_weight = nn.Linear(WIDTH, 1)
        self.coefficient = nn.Linear(WIDTH, RANK)
        self.register_buffer("centers", torch.arange(BINS) * 1.25)
        # Start with diverse distance preferences so the bilinear branch has signal
        # before learning target-specific adjustments to its four channels.
        bins = torch.arange(BINS, dtype=torch.float)
        anchors = torch.tensor([2, 4, 6, 9], dtype=torch.float)
        self.register_buffer("initial_preference", 2.0 - (bins - anchors[:, None]).abs())

    def arms(self, endpoint, center, context, histogram):
        query = self.arm(torch.cat([endpoint, center, context], dim=-1))
        preference = (self.preference(query).reshape(-1, RANK, BINS) + self.initial_preference).sigmoid()
        summary = self.arm_summary(torch.cat([query, histogram], dim=-1))
        return preference, summary

    def forward(self, atoms, edges, bonds, sequence, membership, family,
                triples, distances, *, independent=False):
        atoms = self.atom(atoms)
        bonds = self.bond(bonds)
        for layer in self.layers:
            atoms = layer(atoms, edges, bonds)
        residues = self.sequence(sequence)
        slots, _ = self.read_sequence(self.slots, residues, residues, need_weights=False)
        ligand = atoms.mean(0)
        target, _ = self.read_slots(ligand[None, :], slots, slots, need_weights=False)
        target = target[0]
        base = self.base(torch.cat([ligand, target, ligand * target])).squeeze(-1)
        if triples.shape[0] == 0:
            zero = torch.zeros_like(base)
            return dict(prediction=base, base=base, marginal=zero, excess=zero)

        if distances.ndim != 3 or distances.shape[0] != len(triples) or distances.shape[1] == 0 or distances.shape[2] != 2:
            raise ValueError("Expected finite arm distances for each triple and conformer")
        if not torch.isfinite(distances).all():
            raise ValueError("Nonfinite triplet distances")
        features = membership @ atoms + self.family(family)
        left, pivot, right = features[triples].unbind(dim=1)
        context = target.expand_as(pivot)
        # Normalized radial basis functions smooth distance-bin boundaries.
        basis = (-0.5 * ((distances.unsqueeze(-1) - self.centers) / 1.25).square()).softmax(-1)
        hist = basis.mean(dim=1)
        q_left, h_left = self.arms(left, pivot, context, hist[:, 0])
        q_right, h_right = self.arms(right, pivot, context, hist[:, 1])
        readout = (h_left + h_right) / 2
        weights = self.triplet_weight(readout).squeeze(-1).softmax(dim=0)
        marginal = weights @ self.marginal(readout).squeeze(-1)
        left_score = torch.einsum("kcb,khb->kch", basis[:, :, 0], q_left)
        right_score = torch.einsum("kcb,khb->kch", basis[:, :, 1], q_right)
        excess = joint_excess(left_score, right_score)
        # Exact product-of-marginals counterfactual, with all other inputs fixed.
        if independent:
            excess = torch.zeros_like(excess)
        correction = weights @ (self.coefficient(readout) * excess).sum(-1)
        return dict(prediction=base + marginal + correction, base=base,
                    marginal=marginal, excess=correction)
