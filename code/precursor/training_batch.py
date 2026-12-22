"""Target-homogeneous minibatches for the single-pair pocket model."""

from dataclasses import dataclass

import torch
from torch import nn

from .model import WIDTH, BINS, RANK
from .pocket_v2 import PocketJointAffinity


@dataclass
class PreparedLigand:
    atoms: torch.Tensor
    bonds: torch.Tensor
    edges: torch.Tensor
    member_feature: torch.Tensor
    member_atom: torch.Tensor
    member_weight: torch.Tensor
    family: torch.Tensor
    arms: torch.Tensor
    triples: torch.Tensor
    basis: torch.Tensor
    hist: torch.Tensor
    count: int
    site_basis: torch.Tensor


def prepare_ligand(inputs):
    d = inputs["distances"]
    t = inputs["triples"]
    if len(t):
        ends = t[:, [0, 2]]
        centers = t[:, 1, None].expand_as(ends)
        oriented = torch.stack((ends, centers), dim=-1).reshape(-1, 2)
        arms, inverse = torch.unique(oriented, dim=0, return_inverse=True)
        arm_ids = inverse.reshape(-1, 2)
        # The same two feature centers give the same lengths in every triple.
        first_index = torch.full((len(arms),), len(inverse), dtype=torch.long)
        first_index.scatter_reduce_(0, inverse, torch.arange(len(inverse)), reduce="amin")
        values = d.transpose(1, 2).reshape(-1, d.shape[1])[first_index]
        count = values.shape[1]
        grid = torch.arange(BINS) * 1.25
        basis = (-.5 * ((values[..., None] - grid) / 1.25).square()).softmax(-1)
        hist = basis.mean(1)
        basis = nn.functional.pad(basis, (0, 0, 0, 12 - count))
        family = inputs["family"]
        site = torch.zeros(len(family), 12, BINS)
        degree = torch.bincount(arms[:, 0], minlength=len(family)).clamp_min(1)
        site.index_add_(0, arms[:, 0], basis)
        site = site / degree[:, None, None]
        membership = inputs["membership"]
    else:
        count = 0
        family = torch.empty(0, dtype=torch.long)
        arms = arm_ids = torch.empty(0, 2, dtype=torch.long)
        basis = site = torch.empty(0, 12, BINS)
        hist = torch.empty(0, BINS)
        membership = torch.zeros(0, len(inputs["atoms"]))
    fi, ai = membership.nonzero(as_tuple=True)
    return PreparedLigand(inputs["atoms"], inputs["bonds"], inputs["edges"], fi, ai,
                          membership[fi, ai], family, arms, arm_ids, basis, hist, count, site)


def minibatch(items, device):
    buckets = {}

    def add(key, value):
        buckets.setdefault(key, []).append(value)

    ao = fo = eo = 0
    for i, x in enumerate(items):
        add("atom", x.atoms)
        add("bond", x.bonds)
        add("edge", x.edges.T + ao)
        add("atom_group", torch.full((len(x.atoms),), i, dtype=torch.long))
        add("atom_count", torch.tensor([len(x.atoms)]))
        add("fi", x.member_feature + fo)
        add("ai", x.member_atom + ao)
        add("fw", x.member_weight)
        add("family", x.family)
        add("feat_group", torch.full((len(x.family),), i, dtype=torch.long))
        add("arm", x.arms + fo)
        add("arm_group", torch.full((len(x.arms),), i, dtype=torch.long))
        add("count", torch.full((len(x.arms),), x.count, dtype=torch.long))
        add("triple", x.triples + eo)
        add("triple_group", torch.full((len(x.triples),), i, dtype=torch.long))
        add("basis", x.basis)
        add("hist", x.hist)
        add("site_basis", x.site_basis)
        ao += len(x.atoms)
        fo += len(x.family)
        eo += len(x.arms)
    return {k: torch.cat(v).to(device) for k, v in buckets.items()}


def group_sum(values, ids, size):
    return values.new_zeros((size,) + values.shape[1:]).index_add_(0, ids, values)


class TrainingAffinity(PocketJointAffinity):
    def __init__(self, arm):
        super().__init__(78, 12)
        self.variant = arm
        if arm == "per_conformer":
            self.conformer_query = nn.Linear(BINS, WIDTH, bias=False)
        elif arm != "proposed":
            raise ValueError(arm)

    def forward_batch(self, batch, sequence, pocket, *, disable_coupling=False):
        b = batch
        size = len(b["atom_count"])
        atoms = self.atom(b["atom"])
        bonds = self.bond(b["bond"])
        for layer in self.layers:
            atoms = layer(atoms, b["edge"].T, bonds)
        ligand = group_sum(atoms, b["atom_group"], size) / b["atom_count"][:, None]
        residues = self.sequence(sequence)
        slots, _ = self.read_sequence(self.slots, residues, residues, need_weights=False)
        target, _ = self.read_slots(ligand, slots, slots, need_weights=False)
        base = self.base(torch.cat([ligand, target, ligand * target], -1)).squeeze(-1)
        features = group_sum(atoms[b["ai"]] * b["fw"][:, None].to(atoms.dtype),
                             b["fi"], len(b["family"])) + self.family(b["family"])
        local = None
        if pocket is not None:
            local = self.pocket_encoder(pocket)
            query = atoms + target[b["atom_group"]]
            atom_message, _ = self.read_pocket(query, local, local, need_weights=False)
            pooled = group_sum(atom_message, b["atom_group"], size) / b["atom_count"][:, None]
            base = base + self.pocket_base(torch.cat([ligand, target, pooled], -1)).squeeze(-1)
        if not len(b["arm"]):
            return base.float()
        end, pivot = b["arm"].T
        query = self.arm(torch.cat((features[end], features[pivot], target[b["arm_group"]]), -1))
        summary = self.arm_summary(torch.cat((query, b["hist"]), -1))
        summary = summary[b["triple"]].mean(1)
        groups = b["triple_group"]
        raw = self.triplet_weight(summary).squeeze(-1).float()
        maximum = raw.new_full((size,), -torch.inf)
        maximum.scatter_reduce_(0, groups, raw.detach(), reduce="amax")
        weight = (raw - maximum[groups]).exp()
        weight = weight / group_sum(weight, groups, size)[groups]
        marginal = self.marginal(summary).squeeze(-1)
        logits = self.preference(query).reshape(-1, RANK, BINS) + self.initial_preference
        dynamic = False
        if local is not None and not disable_coupling:
            q = features + target[b["feat_group"]]
            if self.variant == "per_conformer":
                # The same available, incident intraligand distances now condition
                # each chemical site's receptor read separately in each conformer.
                q = q[:, None, :] + self.conformer_query(b["site_basis"])
                dynamic = True
            msg, _ = self.read_pocket(q.reshape(-1, WIDTH), local, local, need_weights=False)
            msg = msg.reshape(q.shape)
            shift = self.shift(torch.cat((msg[end], msg[pivot]), -1))
            if dynamic:
                logits = logits[:, None] + shift.reshape(-1, 12, RANK, BINS)
            else:
                logits = logits + shift.reshape(-1, RANK, BINS)
        # Exact mean reductions over each ligand's actual conformers. The final
        # global term plus its pocket residual is the pocket-conditioned moment.
        if dynamic:
            score = torch.einsum("acb,achb->ach", b["basis"].float(), logits.float().sigmoid())
        else:
            score = torch.einsum("acb,ahb->ach", b["basis"].float(), logits.float().sigmoid())
        score = score.float()
        valid = torch.arange(12, device=score.device)[None] < b["count"][:, None]
        mean = score.sum(1) / b["count"][:, None]
        centered = (score - mean[:, None, :]) * valid[:, :, None]
        left, right = b["triple"].T
        cov = (centered[left] * centered[right]).sum(1) / b["count"][left, None]
        joint = (self.coefficient(summary).float() * cov).sum(-1)
        return base.float() + group_sum(weight * (marginal.float() + joint), groups, size)
