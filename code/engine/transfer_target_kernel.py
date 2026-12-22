import torch

CONFIG = dict(
    ridge=0.25,
    drug_identity=0.12,
    drug_constant=0.18,
    target_identity=0.12,
    target_constant=0.35,
    profile_weight=0.50,
    projection_ridge=0.25,
    cg_tolerance=1e-6,
    cg_max_iterations=600,
)

def _gram(k, n, device):
    k = torch.as_tensor(k, device=device, dtype=torch.float64)
    if k.shape != (n, n) or not torch.isfinite(k).all():
        raise ValueError("Expected a finite square Gram matrix matching the entity order")
    if not torch.allclose(k, k.T, rtol=1e-5, atol=1e-6):
        raise ValueError("Asymmetric Gram matrix")
    return (k + k.T) * 0.5

def _protein_kernels(k, cols, fingerprints):
    # Estimate the feature origin on TRAIN targets only. Unit-scale centered
    # features retain contrast even for high-cosine language model embeddings.
    train_mean = k[:, cols].mean(1)
    centered = k - train_mean[:, None] - train_mean[None, :] + train_mean[cols].mean()
    length = centered.diagonal().clamp_min(1e-10).sqrt()
    sequence = centered / (length[:, None] * length[None, :])

    # Project the centered activity profile of an unseen target from its
    # sequence similarities to TRAIN targets. A measured target can use its
    # observed profile directly. All columns of the profile are built from TRAIN.
    k_train = k[cols][:, cols].clone()
    k_train.diagonal().add_(CONFIG["projection_ridge"])
    projection = torch.cholesky_solve(k[:, cols].T, torch.linalg.cholesky(k_train)).T
    projected = projection @ fingerprints.T
    projected[cols] = fingerprints.T
    projected = projected / torch.linalg.vector_norm(projected, dim=1, keepdim=True).clamp_min(1.)
    weight = CONFIG["profile_weight"]
    joint = (1. - weight) * sequence + weight * (projected @ projected.T)
    return {"sequence": sequence, "profile": joint}

def _solve(kd, d_eigen, kt, observed, rhs):
    """Observed-cell dual solve with a full-grid spectral preconditioner."""
    ridge = CONFIG["ridge"]
    norm = torch.linalg.vector_norm(rhs)
    if norm.item() == 0:
        return torch.zeros_like(rhs)

    ds, dv = d_eigen
    ts, tv = torch.linalg.eigh(kt)
    denom = ds.clamp_min(0)[:, None] * ts.clamp_min(0)[None, :] + ridge

    def apply(x):
        return (kd @ x @ kt).masked_fill(~observed, 0.) + ridge * x

    def precondition(r):
        rotated = dv.T @ r @ tv
        return (dv @ (rotated / denom) @ tv.T).masked_fill(~observed, 0.)

    x = torch.zeros_like(rhs)
    r = rhs.clone()
    z = precondition(r)
    direction = z.clone()
    rz = (r * z).sum()
    tolerance = CONFIG["cg_tolerance"] * norm
    for _ in range(CONFIG["cg_max_iterations"]):
        product = apply(direction)
        curvature = (direction * product).sum()
        if not torch.isfinite(curvature) or curvature <= 0.:
            raise RuntimeError("Non-positive curvature in the masked kernel solve")
        step = rz / curvature
        x += step * direction
        r -= step * product
        if torch.linalg.vector_norm(r) <= tolerance:
            if torch.linalg.vector_norm(rhs-apply(x)) <= tolerance * 1.1:
                return x
        z = precondition(r)
        next_rz = (r * z).sum()
        direction = z + (next_rz / rz) * direction
        rz = next_rz
    raise RuntimeError(f"Unconverged kernel solve: relative residual {(torch.linalg.vector_norm(rhs-apply(x))/norm).item():.3g}")

@torch.no_grad()
def fit_predict(kd, kt_dict, y, mask, query_idx, device):
    """Return {name_sequence, name_profile} vectors for query_idx=(drug_ids, target_ids).

    kd and kt_dict hold positive semidefinite structure-only Gram matrices.
    y and the Boolean observation mask share [all drugs, all targets] order.
    Neither held-out measurements nor missing entries enter the solver.
    """
    shape = y.shape
    if len(shape) != 2 or mask.shape != shape or not kt_dict or len(query_idx) != 2:
        raise ValueError("Expected matched [D,T] labels/membership, target kernels and indexed queries")
    observed = torch.as_tensor(mask, device=device)
    if observed.dtype != torch.bool or not observed.any():
        raise ValueError("An explicit nonempty Boolean TRAIN mask is required")
    rows = torch.where(observed.any(1))[0]
    cols = torch.where(observed.any(0))[0]
    query_d, query_t = (torch.as_tensor(i, device=device, dtype=torch.long) for i in query_idx)
    if (query_d.ndim != 1 or query_t.shape != query_d.shape or
            torch.any((query_d < 0) | (query_d >= shape[0]) | (query_t < 0) | (query_t >= shape[1]))):
        raise ValueError("Invalid drug/target query indices")
    observed = observed[rows][:, cols]
    labels = torch.as_tensor(y, device=device, dtype=torch.float64)[rows][:, cols].masked_fill(~observed, 0.)
    if not torch.isfinite(labels).all():
        raise ValueError("Invalid affinity value in TRAIN")
    mean = labels.sum() / observed.sum()
    rhs = (labels - mean).masked_fill(~observed, 0.)
    centered = (labels - labels.sum(0) / observed.sum(0)).masked_fill(~observed, 0.)
    fingerprints = centered / torch.linalg.vector_norm(centered, dim=0).clamp_min(1e-12)

    # Multiplying two kernels with constant terms explicitly includes both
    # additive main effects. The drug identity term captures the across-target
    # response of a seen ligand even when the query protein has no measurements.
    kd = _gram(kd, shape[0], device)
    kd.diagonal().add_(CONFIG["drug_identity"])
    to_drug = kd[:, rows] + CONFIG["drug_constant"]
    train_drug = to_drug[rows]
    eigen = torch.linalg.eigh(train_drug)

    out = {}
    for name, source in kt_dict.items():
        k = _gram(source, shape[1], device)
        for variant, target in _protein_kernels(k, cols, fingerprints).items():
            target.diagonal().add_(CONFIG["target_identity"])
            to_target = target[:, cols] + CONFIG["target_constant"]
            dual = _solve(train_drug, eigen, to_target[cols], observed, rhs)
            predictions = (to_drug @ dual @ to_target.T)[query_d, query_t] + mean
            if not torch.isfinite(predictions).all():
                raise RuntimeError(f"Nonfinite output in {name}_{variant}")
            out[f"{name}_{variant}"] = predictions.cpu().numpy()
    return out
