import math

import torch

from transfer_target_kernel import _gram

CONFIG = dict(rank=32, epochs=200, seed=20261204, learning_rate=0.025, final_lr=0.001,
              factor_penalty=2.0, bias_penalty=0.4, drug_identity=0.12, protein_identity=0.12)

@torch.no_grad()
def _features(gram, train_ids, identity, center):
    if center:
        # Define the origin with training proteins only; centering the complete
        # target panel would change a prediction when a new query is appended.
        mean = gram[:, train_ids].mean(1)
        gram = gram - mean[:, None] - mean[None, :] + mean[train_ids].mean()
        norms = gram.diagonal().clamp_min(1e-10).sqrt()
        gram = gram / (norms[:, None] * norms[None, :])
    cross = gram.index_select(1, train_ids)
    idx = torch.arange(len(train_ids), device=train_ids.device)
    cross[train_ids, idx] += identity
    eigenvalues, axes = torch.linalg.eigh(cross[train_ids])
    if eigenvalues.min() < identity / 2:
        raise ValueError("Entity kernel is not sufficiently positive semidefinite")
    # For a trained entity this gives exactly the regularized kernel embedding.
    # A new entity can use only the similarity of its structure to TRAIN entities.
    return ((cross @ axes) / eigenvalues.sqrt()[None, :]).float()

def fit_predict(kd, kt, y, mask, query_idx, device):
    """Fit once and return native-unit affinity in query_idx=(drug_ids,target_ids) order."""
    if y.ndim != 2 or y.shape != mask.shape or len(query_idx) != 2:
        raise ValueError("Expected matching label and TRAIN matrices and indexed queries")
    membership = torch.as_tensor(mask, device=device)
    if membership.dtype != torch.bool or not membership.any():
        raise ValueError("Nonempty Boolean TRAIN required")
    drugs = torch.where(membership.any(1))[0]
    targets = torch.where(membership.any(0))[0]
    d, t = y.shape
    qd, qt = (torch.as_tensor(idx, device=device, dtype=torch.long) for idx in query_idx)
    if (qd.ndim != 1 or qd.shape != qt.shape or torch.any((qd < 0) | (qd >= d) | (qt < 0) | (qt >= t))):
        raise ValueError("Invalid query drug or target")

    xd = _features(_gram(kd, d, device), drugs, CONFIG["drug_identity"], False)
    xt = _features(_gram(kt, t, device), targets, CONFIG["protein_identity"], True)
    mask_train = membership[drugs][:,targets]
    observed = torch.as_tensor(y, device=device, dtype=torch.float64)[drugs][:,targets][mask_train]
    if not torch.isfinite(observed).all():
        raise ValueError("Missing TRAIN measurement")
    mean = observed.mean()
    scale = observed.std(unbiased=False)
    if scale.item() <= 1e-12:
        return mean.expand(len(qd)).cpu().numpy().copy()
    response = torch.zeros(mask_train.shape, device=device, dtype=torch.float32)
    response[mask_train] = ((observed - mean) / scale).float()
    x, z = xd[drugs].contiguous(), xt[targets].contiguous()
    rank = min(CONFIG["rank"], x.shape[1], z.shape[1])
    generator = torch.Generator(device="cpu").manual_seed(CONFIG["seed"])
    def factor(n):
        init = torch.randn(n, rank, generator=generator, device="cpu", dtype=torch.float32) * 0.05
        return torch.nn.Parameter(init.to(device))

    # Use the same unregularized TRAIN center for all rows. The interaction
    # factors and both additive offsets have distinct smoothness penalties.
    left, right = factor(x.shape[1]), factor(z.shape[1])
    bd = torch.nn.Parameter(x.new_zeros(x.shape[1]))
    bt = torch.nn.Parameter(z.new_zeros(z.shape[1]))
    with torch.enable_grad():
        optimizer = torch.optim.Adam([left, right, bd, bt], lr=CONFIG["learning_rate"])
        for epoch in range(CONFIG["epochs"]):
            phase = epoch / (CONFIG["epochs"]-1)
            lr = CONFIG["final_lr"] + (CONFIG["learning_rate"]-CONFIG["final_lr"]) * (1+math.cos(math.pi*phase))/2
            optimizer.param_groups[0]["lr"] = lr
            pred = (x @ left) @ (z @ right).T + (x @ bd)[:,None] + (z @ bt)[None,:]
            error = (pred-response).masked_fill(~mask_train, 0.)
            penalty = CONFIG["factor_penalty"] * (left.square().sum() + right.square().sum())
            penalty += CONFIG["bias_penalty"] * (bd.square().sum() + bt.square().sum())
            loss = (error.square().sum() + penalty) / observed.numel()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        u, v = xd @ left, xt @ right
        values = (u[qd] * v[qt]).sum(1) + (xd @ bd)[qd] + (xt @ bt)[qt]
        predictions = mean + scale * values.double()
        if not torch.isfinite(predictions).all():
            raise RuntimeError("Nonfinite latent-model output")
        return predictions.cpu().numpy()
