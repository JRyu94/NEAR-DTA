from __future__ import annotations
"""Single-pair reference model. Ligand and receptor coordinates use separate frames."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import BINS, RANK, WIDTH, JointGeometryAffinity, joint_excess, mlp


@dataclass(frozen=True)
class Pocket:
    """One qualified single-chain atlas pocket, already aligned to the query.

    residue_index is the unique index in the aligned query sequence. Each
    row in scalar must be frame-invariant. confidence is pLDDT in [0,1].
    Unqualified sources should be passed to the model as pocket=None.
    """

    scalar: Tensor            # [P,48]
    region: Tensor            # [P] ATP core / DFG-back extension / shell
    confidence: Tensor        # [P]
    residue_index: Tensor     # [P]
    ca: Tensor | None         # [P,3] angstroms


class PocketMessageLayer(nn.Module):
    """Scalar continuous-filter convolution over fixed pocket coordinates."""

    def __init__(self):
        super().__init__()
        self.sender = nn.Linear(WIDTH, WIDTH, bias=False)
        self.filter = mlp(17, WIDTH)
        self.update = mlp(2 * WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x, graph):
        neighbors = torch.zeros_like(x)
        if graph is not None:
            source, destination, edge_inputs, degree = graph
            messages = self.sender(x[source]) * self.filter(edge_inputs)
            neighbors = neighbors.index_add(0, destination, messages) / degree
        return self.norm(x + self.update(torch.cat((x, neighbors), dim=-1)))


class PocketEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(52, WIDTH)
        self.layers = nn.ModuleList(PocketMessageLayer() for _ in range(3))
        self.register_buffer("centers", torch.linspace(0., 24., 16))

    def graph(self, ca, residue_index):
        # Inputs already sorted by residue index for deterministic ties.
        distances = torch.cdist(ca, ca, compute_mode="donot_use_mm_for_euclid_dist")
        consecutive = (residue_index[:, None] - residue_index[None, :]).abs() == 1
        self_mask = torch.eye(len(ca), device=ca.device, dtype=torch.bool)
        nearest = distances.masked_fill(self_mask, torch.inf).argsort(dim=-1, stable=True)
        incoming = consecutive.scatter(1, nearest[:, :min(12, len(ca)-1)], True)
        destination, source = incoming.nonzero(as_tuple=True)
        lengths = distances[destination, source]
        radial = (-0.5 * ((lengths[:, None] - self.centers) / 1.6).square()).exp()
        edge_inputs = torch.cat((radial, consecutive[destination, source, None].to(radial.dtype)), dim=-1)
        degree = incoming.sum(-1, keepdim=True).clamp_min(1)
        return source, destination, edge_inputs, degree

    def forward(self, pocket, *, node_only=False):
        scalar, region, confidence, positions = (
            pocket.scalar, pocket.region, pocket.confidence, pocket.residue_index)
        n = len(scalar)
        if n == 0 or scalar.shape != (n, 48) or any(x.shape != (n,) for x in (region, confidence, positions)):
            raise ValueError("Pocket rows must contain 48 scalars, a region, a confidence and an index")
        if not torch.isfinite(scalar).all() or not ((confidence >= 0) & (confidence <= 1)).all():
            raise ValueError("Invalid pocket scalars or normalized confidence")
        if positions.dtype not in (torch.int32, torch.int64) or (positions < 0).any() or len(positions.unique()) != n:
            raise ValueError("Expected unique query-sequence indices from one verified chain")
        order = positions.argsort()
        types = F.one_hot(region.long(), num_classes=3).to(scalar.dtype)
        x = self.project(torch.cat((scalar, types, confidence[:, None]), dim=-1)[order])
        graph = None
        if not node_only:
            if pocket.ca is None or pocket.ca.shape != (n, 3) or not torch.isfinite(pocket.ca).all():
                raise ValueError("A qualified geometric pocket requires finite CA coordinates")
            graph = self.graph(pocket.ca[order], positions[order])
        for layer in self.layers:
            x = layer(x, graph)
        return x


class PocketJointAffinity(JointGeometryAffinity):
    """Local residues condition a 2D residual and the joint distance preference.

    independent=True replaces joint moments with product-marginals everywhere.
    couple_pocket=False disables the pocket correction to joint preferences
    while retaining the pocket contribution to the 2D affinity head.
    """

    def __init__(self, atom_dim, bond_dim, seq_dim=1280):
        super().__init__(atom_dim, bond_dim, seq_dim)
        self.pocket_encoder = PocketEncoder()
        self.read_pocket = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.pocket_base = mlp(3 * WIDTH, 1)
        self.shift = mlp(2 * WIDTH, RANK * BINS)

    def geometry(self, features, triples, distances, target, feature_messages,
                 *, independent):
        if distances.ndim != 3 or distances.shape[0] != len(triples) or distances.shape[1] == 0 or distances.shape[2] != 2:
            raise ValueError("Expected two arm distances per triple and conformer")
        if not torch.isfinite(distances).all() or (distances < 0).any():
            raise ValueError("Invalid intraligand distance")
        basis = (-0.5 * ((distances.unsqueeze(-1) - self.centers) / 1.25).square()).softmax(-1)
        hist = basis.mean(dim=1)
        # Endpoint symmetry: both arms share query, preference, shift, and summary weights.
        ends = triples[:, [0, 2]]
        pivot = triples[:, 1]
        joint_input = torch.cat((features[ends], features[pivot, None].expand(-1, 2, -1),
                                 target.expand(len(triples), 2, WIDTH)), dim=-1)
        query = self.arm(joint_input)
        logits = self.preference(query).reshape(-1, 2, RANK, BINS) + self.initial_preference
        readout = self.arm_summary(torch.cat((query, hist), dim=-1)).mean(dim=1)
        weights = self.triplet_weight(readout).squeeze(-1).softmax(dim=0)
        marginal = weights @ self.marginal(readout).squeeze(-1)
        zero = torch.zeros_like(marginal)
        if independent or distances.shape[1] == 1:
            return marginal, zero, zero
        coefficient = self.coefficient(readout)

        def aggregate(arm_logits):
            scores = torch.einsum("kcab,kahb->kcah", basis, arm_logits.sigmoid())
            excess = joint_excess(scores[:, :, 0], scores[:, :, 1])
            return weights @ (coefficient * excess).sum(-1)

        global_joint = aggregate(logits)
        if feature_messages is None:
            return marginal, global_joint, zero
        local = torch.cat((feature_messages[ends],
                           feature_messages[pivot, None].expand(-1, 2, -1)), dim=-1)
        shift = self.shift(local).reshape_as(logits)
        return marginal, global_joint, aggregate(logits + shift) - global_joint

    def forward(self, atoms, edges, bonds, sequence, membership, family,
                triples, distances, *, pocket=None, independent=False,
                node_only=False, couple_pocket=True):
        atoms = self.atom(atoms)
        bonds = self.bond(bonds)
        for layer in self.layers:
            atoms = layer(atoms, edges, bonds)
        residues = self.sequence(sequence)
        slots, _ = self.read_sequence(self.slots, residues, residues, need_weights=False)
        ligand = atoms.mean(0)
        target, _ = self.read_slots(ligand[None, :], slots, slots, need_weights=False)
        target = target[0]
        base = self.base(torch.cat((ligand, target, ligand * target))).squeeze(-1)
        zero = torch.zeros_like(base)
        pocket_base = zero
        feature_messages = None
        use_geometry = triples.shape[0] > 0
        features = membership @ atoms + self.family(family) if use_geometry else atoms[:0]
        if pocket is not None:
            if (pocket.residue_index >= len(sequence)).any():
                raise ValueError("Pocket index exceeds the length of the input sequence")
            local = self.pocket_encoder(pocket, node_only=node_only)
            queries = torch.cat((atoms, features)) if couple_pocket else atoms
            messages, _ = self.read_pocket(queries + target, local, local, need_weights=False)
            pocket_base = self.pocket_base(torch.cat((ligand, target, messages[:len(atoms)].mean(0)))).squeeze(-1)
            if couple_pocket:
                feature_messages = messages[len(atoms):]
        marginal, global_joint, delta = (zero, zero, zero)
        if use_geometry:
            marginal, global_joint, delta = self.geometry(features, triples, distances, target,
                                                         feature_messages, independent=independent)
        return dict(prediction=base + marginal + global_joint + pocket_base + delta,
                    base=base, marginal=marginal, excess=global_joint,
                    pocket_base=pocket_base, pocket_delta=delta)
