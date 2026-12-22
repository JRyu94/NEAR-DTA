from collections import defaultdict

import numpy as np

import torch

CONFIG = {
    "bias_iterations": 16,
    "bias_prior_cells": 5.0,
    "pocket_fraction": 0.55,
    "response_fraction": 0.30,
    "response_projection_ridge": 0.30,
    "independent_profile_ridge": 0.20,
    "transfer_ridge": 0.22,
    "local_reliability_cells": 10.0,
}

def _gram(k, size, device):
    values = torch.as_tensor(k, device=device, dtype=torch.float64)
    if (values.shape != (size, size) or not torch.isfinite(values).all()
            or not torch.allclose(values, values.T, rtol=1e-5, atol=1e-6)):
        raise ValueError("Invalid aligned structure kernel")
    return (values + values.T) * 0.5

def _smooth(k, train_ids, output, ridge):
    """Kernel interpolation with per-observation ridge, shared over output columns."""
    cross = k[:, train_ids]
    local = cross[train_ids].clone()
    local.diagonal().add_(ridge)
    weights = torch.cholesky_solve(output, torch.linalg.cholesky(local))
    return cross @ weights

def _main_effects(observed, values, kd, kt):
    rows = observed.sum(1)
    cols = observed.sum(0)
    rd = torch.where(rows > 0)[0]
    ct = torch.where(cols > 0)[0]
    mu = values.sum() / rows.sum()
    bt = torch.zeros_like(cols, dtype=values.dtype)
    prior = CONFIG["bias_prior_cells"]
    for _ in range(CONFIG["bias_iterations"]):
        bd = (values - mu - bt).masked_fill(~observed, 0.).sum(1) / (rows + prior)
        bt = (values - mu - bd[:, None]).masked_fill(~observed, 0.).sum(0) / (cols + prior)
    drug = _smooth(kd, rd, bd[rd, None], CONFIG["transfer_ridge"]).flatten()
    target = _smooth(kt, ct, bt[ct, None], CONFIG["transfer_ridge"]).flatten()
    drug[rd], target[ct] = bd[rd], bt[ct]
    return mu + drug[:, None] + target[None, :]

def _conditional_kernel(k, signal, observed):
    # Residual profiles are supervised features. Absent entities acquire a
    # feature by out-of-sample interpolation from TRAIN structures only.
    ids = torch.where(observed.any(1))[0]
    feature = signal[ids]
    feature = feature / torch.linalg.vector_norm(feature, dim=1, keepdim=True).clamp_min(1e-8)
    all_features = _smooth(k, ids, feature, CONFIG["response_projection_ridge"])
    all_features[ids] = feature
    # A weak projected response vector retains small norm and low influence.
    all_features /= torch.linalg.vector_norm(all_features, dim=1, keepdim=True).clamp_min(1.)
    w = CONFIG["response_fraction"]
    return (1.-w) * k + w * (all_features @ all_features.T)

def _row_duals(k, signal, membership):
    """Each row solves exactly its own observed-column system; share equal systems."""
    rows_by_mask = defaultdict(list)
    mask_cpu = membership.cpu().numpy()
    for i, mask in enumerate(mask_cpu):
        if mask.any():
            rows_by_mask[np.packbits(mask).tobytes()].append(i)
    singles = defaultdict(list)
    alpha = torch.zeros_like(signal)
    for members in rows_by_mask.values():
        idx = np.flatnonzero(mask_cpu[members[0]])
        if len(members) == 1:
            singles[len(idx)].append((members[0], idx))
            continue
        rows = torch.as_tensor(members, device=k.device)
        cols = torch.as_tensor(idx, device=k.device)
        system = k.index_select(0, cols).index_select(1, cols)
        system.diagonal().add_(CONFIG["independent_profile_ridge"])
        rhs = signal[rows[:, None], cols]
        sols = torch.cholesky_solve(rhs.T.contiguous(), torch.linalg.cholesky(system)).T
        alpha[rows[:, None], cols] = sols
    # Distinct masks of the same size permit batched small Cholesky solves.
    for n, items in singles.items():
        chunk_size = max(1, min(256, 1024 * 1024 // (n*n)))
        for start in range(0, len(items), chunk_size):
            group = items[start:start+chunk_size]
            rows = torch.as_tensor([i for i, _ in group], device=k.device)
            cols = torch.as_tensor(np.stack([v for _, v in group]), device=k.device)
            systems = k[cols[:, :, None], cols[:, None, :]]
            systems.diagonal(dim1=1, dim2=2).add_(CONFIG["independent_profile_ridge"])
            rhs = signal[rows[:, None], cols].unsqueeze(-1)
            sols = torch.cholesky_solve(rhs, torch.linalg.cholesky(systems)).squeeze(-1)
            alpha[rows[:, None], cols] = sols
    return alpha

def _row_conditional(source_kernel, output_kernel, signal, observed):
    n = observed.sum(1)
    supported = torch.where(n > 0)[0]
    alpha = _row_duals(output_kernel, signal, observed)
    local = alpha[supported] @ output_kernel.T
    confidence = n[supported].to(signal.dtype) / (n[supported] + CONFIG["local_reliability_cells"])
    # Numerous, truly observed outputs yield a more reliable per-entity fitted profile.
    fitted = _smooth(source_kernel, supported, local, CONFIG["transfer_ridge"] / confidence)
    fitted[supported] = (confidence[:, None] * local + (1.-confidence[:, None]) * fitted[supported])
    return fitted

@torch.no_grad()
def fit_predict(kd, kt, y, mask, idx, device):
    """Return local_drug and local_target predictions for paired query indices.

    kd is [D,D], kt contains domain and pocket [T,T]; y and Boolean TRAIN
    mask are [D,T]. Only y[mask] is read. Each return vector is in native units.
    """
    shape = y.shape
    if len(shape) != 2 or mask.shape != shape or len(idx) != 2:
        raise ValueError("Incompatible panel or query indices")
    seen = torch.as_tensor(mask, device=device)
    if seen.dtype != torch.bool or not seen.any():
        raise ValueError("A nonempty Boolean TRAIN mask is required")
    d, t = (torch.as_tensor(ids, device=device, dtype=torch.long) for ids in idx)
    if d.ndim != 1 or d.shape != t.shape or ((d < 0) | (d >= shape[0]) | (t < 0) | (t >= shape[1])).any():
        raise ValueError("Invalid query indices")
    values = torch.zeros(shape, device=device, dtype=torch.float64)
    values[seen] = torch.as_tensor(y, device=device, dtype=torch.float64)[seen]
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite TRAIN value")
    drug = _gram(kd,shape[0],device)
    pk = CONFIG["pocket_fraction"]
    target = pk * _gram(kt["pocket"],shape[1],device) + (1.-pk) * _gram(kt["domain"],shape[1],device)
    bias = _main_effects(seen,values,drug,target)
    residual = (values - bias).masked_fill(~seen, 0.)
    dk = _conditional_kernel(drug,residual,seen)
    tk = _conditional_kernel(target,residual.T,seen.T)
    local_drug = _row_conditional(drug, tk, residual, seen)
    local_target = _row_conditional(target, dk, residual.T, seen.T)
    outputs = {"local_drug": bias[d,t] + local_drug[d,t],
               "local_target": bias[d,t] + local_target[t,d]}
    if not all(torch.isfinite(v).all() for v in outputs.values()):
        raise FloatingPointError("Nonfinite local profile estimate")
    return {name:v.cpu().numpy() for name,v in outputs.items()}
