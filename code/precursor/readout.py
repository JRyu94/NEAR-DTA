"""Atom-environment to pocket-residue readout for the KIBA geometry model."""

import torch
from torch import nn
from torch.nn import functional as F

from .training_batch import TrainingAffinity as BaselineAffinity
from .training_batch import group_sum


class PocketPairReadout(nn.Module):
    """Pool bounded low-rank similarities over all actual atom–residue pairs."""

    def __init__(self):
        super().__init__()
        self.heads = 4
        self.rank = 8
        width = self.heads * self.rank
        self.atom_environment = nn.Linear(78 + 78 + 12, width)
        self.pocket_sequence = nn.Linear(1280, width, bias=False)
        self.pocket_scalar = nn.Linear(48 + 3 + 1, width)
        self.output = nn.Linear(self.heads, 1, bias=False)
        # Nest the inherited model exactly at step zero.
        nn.init.zeros_(self.output.weight)

    def forward(self, atoms, bonds, edges, groups, counts, sequence, pocket):
        source, dest = edges
        neighbor = torch.cat((atoms[source], bonds), dim=-1)
        degree = atoms.new_zeros(len(atoms)).index_add_(0, dest, atoms.new_ones(len(dest))).clamp_min_(1)
        environment = group_sum(neighbor, dest, len(atoms)) / degree[:, None]
        query = self.atom_environment(torch.cat((atoms, environment), dim=-1))

        # This mapping is authenticated by the input preparation and supports
        # nonsorted pocket rows. Keep each sequence token paired to its node.
        residues = sequence.index_select(0, pocket.residue_index.long())
        scalar = torch.cat((pocket.scalar, F.one_hot(pocket.region.long(), 3).to(residues.dtype),
                            pocket.confidence[:, None]), dim=-1)
        key = self.pocket_sequence(F.layer_norm(residues, (1280,))) + self.pocket_scalar(scalar)
        query = F.normalize(query.reshape(-1, self.heads, self.rank), dim=-1)
        key = F.normalize(key.reshape(-1, self.heads, self.rank), dim=-1)
        similarity = torch.einsum("ahr,phr->ahp", query, key).float()
        # Cosine*4 is bounded in [-4,4]. Mean over pocket rows and then
        # compound-specific atoms is exactly the mean over that pair set.
        per_atom = (similarity * 4.).exp().mean(-1)
        per_ligand = group_sum(per_atom, groups, len(counts)) / counts[:, None]
        return self.output(per_ligand.log()).squeeze(-1)


class TrainingAffinity(BaselineAffinity):
    """Inherited predictions plus a readout for residue-verified pockets."""

    def __init__(self, arm):
        super().__init__(arm)
        self.pair_readout = PocketPairReadout()

    def forward_batch(self, batch, sequence, pocket, *, disable_coupling=False,
                      disable_new_readout=False):
        prediction = super().forward_batch(batch, sequence, pocket, disable_coupling=disable_coupling)
        if pocket is None or disable_new_readout:
            return prediction
        correction = self.pair_readout(batch["atom"], batch["bond"], batch["edge"].T,
                                       batch["atom_group"], batch["atom_count"], sequence, pocket)
        return prediction + correction

    def forward(self, atoms, edges, bonds, sequence, membership, family, triples, distances,
                *, pocket=None, independent=False, node_only=False, couple_pocket=True,
                disable_new_readout=False):
        result = super().forward(atoms, edges, bonds, sequence, membership, family, triples,
                                 distances, pocket=pocket, independent=independent,
                                 node_only=node_only, couple_pocket=couple_pocket)
        correction = result["prediction"].new_zeros(())
        if pocket is not None and not disable_new_readout:
            groups = torch.zeros(len(atoms), dtype=torch.long, device=atoms.device)
            counts = torch.tensor([len(atoms)], device=atoms.device)
            correction = self.pair_readout(atoms, bonds, edges, groups, counts, sequence, pocket)[0]
        result["pocket_pair_readout"] = correction
        result["prediction"] = result["prediction"] + correction
        return result
