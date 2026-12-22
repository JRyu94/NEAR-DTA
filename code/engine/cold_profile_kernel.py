import torch

CONFIG = {
    "ridge": 0.25,
    "target_identity_weight": 0.5,
    "mean_pseudocount": 2.0,
    "cg_relative_tolerance": 1e-7,
    "cg_max_iterations": 350,
    "dtype": "float64",
}

def _solve_profile(kd, kt, mask, centered, initial):
    """Solve the observed submatrix of Kd x Kt plus ridge, in matrix form."""
    ridge = CONFIG["ridge"]
    rhs_norm = torch.linalg.vector_norm(centered)
    if rhs_norm.item() == 0.0:
        return torch.zeros_like(centered)

    def apply(x):
        return (kd @ x @ kt).masked_fill(~mask, 0.0) + ridge * x

    # Restrict the full-grid inverse to observed entries. This is an SPD
    # preconditioner; the objective and residual use the observed system only.
    eig_d, vec_d = torch.linalg.eigh(kd)
    eig_t, vec_t = torch.linalg.eigh(kt)
    denom = eig_d.clamp_min(0)[:, None] * eig_t.clamp_min(0)[None, :] + ridge

    def precondition(r):
        freq = vec_d.T @ r @ vec_t
        return (vec_d @ (freq / denom) @ vec_t.T).masked_fill(~mask, 0.0)

    x = initial.clone()
    r = centered - apply(x)
    threshold = CONFIG["cg_relative_tolerance"] * rhs_norm
    if torch.linalg.vector_norm(r) <= threshold:
        return x
    z = precondition(r)
    direction = z.clone()
    rz = torch.sum(r * z)
    for _ in range(CONFIG["cg_max_iterations"]):
        product = apply(direction)
        curvature = torch.sum(direction * product)
        if not torch.isfinite(curvature) or curvature <= 0:
            raise RuntimeError("Profile kernel lost positive curvature")
        step = rz / curvature
        x.add_(step * direction)
        r.sub_(step * product)
        if torch.linalg.vector_norm(r) <= threshold:
            if torch.linalg.vector_norm(centered - apply(x)) <= 1.05 * threshold:
                return x
        z = precondition(r)
        rz_next = torch.sum(r * z)
        direction = z + (rz_next / rz) * direction
        rz = rz_next
    relative = (torch.linalg.vector_norm(centered - apply(x)) / rhs_norm).item()
    raise RuntimeError(f"Profile kernel CG did not converge (relative residual {relative:g})")

@torch.no_grad()
def fit_predict(k, ys, train_mask, device):
    """Return NumPy drug-by-target predictions for independent and shared tasks.

    k is the chemical Gram matrix for all drugs. ys may also contain finite
    held-out labels: only entries explicitly selected by train_mask are used.
    Unobserved targets default to the training-set mean.
    """
    gram = torch.as_tensor(k, device=device, dtype=torch.float64)
    values = torch.as_tensor(ys, device=device, dtype=torch.float64)
    mask = torch.as_tensor(train_mask, device=device, dtype=torch.bool)
    if (values.ndim != 2 or mask.shape != values.shape
            or gram.shape != (values.shape[0], values.shape[0])):
        raise ValueError("Expected Gram [D,D] and labels/mask [D,T]")
    if not mask.any() or not torch.isfinite(values[mask]).all():
        raise ValueError("Training mask must select finite observations")
    if not torch.isfinite(gram).all() or not torch.allclose(gram, gram.T, atol=1e-6, rtol=1e-6):
        raise ValueError("Chemical Gram matrix must be finite and symmetric")
    gram = (gram + gram.T) * 0.5
    rows = torch.nonzero(mask.any(dim=1), as_tuple=True)[0]
    cols = torch.nonzero(mask.any(dim=0), as_tuple=True)[0]
    seen = mask[rows][:, cols]
    y = values[rows][:, cols].masked_fill(~seen, 0.0)
    population_mean = y.sum() / seen.sum()
    n = seen.sum(dim=0)
    pseudocount = CONFIG["mean_pseudocount"]
    means = (y.sum(dim=0) + pseudocount * population_mean) / (n + pseudocount)
    centered = (y - means).masked_fill(~seen, 0.0)
    to_train = gram.index_select(1, rows)
    kd = to_train.index_select(0, rows)

    # With zero-filled, mean-centered columns, dot products use only shared
    # training drugs. The Gram construction is PSD even for unequal overlaps.
    # Center on the unshrunk column mean here: a singleton carries no evidence
    # of cross-target covariance, even when its response differs from the prior.
    profile = (y - y.sum(dim=0) / n).masked_fill(~seen, 0.0)
    profile /= torch.linalg.vector_norm(profile, dim=0).clamp_min(1e-12)
    identity_weight = CONFIG["target_identity_weight"]
    kt = (1 - identity_weight) * (profile.T @ profile)
    kt.diagonal().fill_(1.0)

    separate = torch.zeros_like(centered)
    for col in range(len(cols)):
        idx = torch.nonzero(seen[:, col], as_tuple=True)[0]
        block = kd.index_select(0, idx).index_select(1, idx)
        block.diagonal().add_(CONFIG["ridge"])
        separate[idx, col] = torch.cholesky_solve(
            centered[idx, col, None], torch.linalg.cholesky(block)
        ).squeeze(1)
    shared = _solve_profile(kd, kt, seen, centered, separate)
    output = {}
    for name, prediction in (("separate", to_train @ separate), ("profile", to_train @ shared @ kt)):
        full = population_mean.expand_as(values).clone()
        full[:, cols] = means + prediction
        if not torch.isfinite(full).all():
            raise RuntimeError(f"Nonfinite predictions for {name}")
        output[name] = full.cpu().numpy()
    return output
