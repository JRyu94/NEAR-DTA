"""Target grouping, batch budget and scaffold macro error of the precursor."""
from collections import defaultdict

import numpy as np


def group_rows(rows):
    indices = defaultdict(list)
    for i, (_, target, *_) in enumerate(rows):
        indices[target].append(i)
    return indices


def epoch_batches(groups, rows, ligands, cfg, rng):
    batches = []
    for target in sorted(groups):
        indices = groups[target].copy()
        if rng:
            rng.shuffle(indices)
        batch = []
        triples = arms = 0
        for idx in indices:
            item = ligands[rows[idx][0]]
            ntrip, narm = len(item.triples), len(item.arms)
            if batch and (len(batch) >= cfg["batch_max_pairs"] or
                          triples + ntrip > cfg["batch_max_triples"] or arms + narm > cfg["batch_max_arms"]):
                batches.append((target, batch))
                batch = []
                triples = arms = 0
            batch.append(idx)
            triples += ntrip
            arms += narm
        if batch:
            batches.append((target, batch))
    if rng:
        rng.shuffle(batches)
    return batches


def metrics(rows, predictions, scaffolds):
    labels = np.asarray([r[2] for r in rows], dtype=np.float64)
    error = predictions - labels
    absolute = np.abs(error)
    square = np.square(error)
    sums = defaultdict(list)
    for (smiles, _, _), e in zip(rows, square):
        sums[scaffolds[smiles]].append(e)
    return dict(pair_mse=float(square.mean()), pair_mae=float(absolute.mean()),
                scaffold_macro_mse=float(np.mean([np.mean(x) for x in sums.values()])))
