import numpy as np

from scipy import sparse

from scipy.linalg import eigh

from scipy.optimize import minimize

from scipy.special import softmax

from panel_axes_model import DESIGN as AXES_DESIGN

from panel_axes_model import train_episodes

CHANNELS = ("circular", "pharmacophore", "topology")

DESIGN = dict(seed=20261204, inner_folds=3, drug_neighbors=24, target_neighbors=16,
              neighbor_temperature=0.10, own_mass=0.65, missing_mass=0.025,
              effects_ridge=3.0, effects_iterations=12, pocket_rank=4,
              intercept_ridge=0.001, slope_ridge=0.003, optimizer_steps=200)

def _neighbors(kernel, query_ids, seen, count):
    """Sparse normalized weights conditional on the identities in the support."""
    k = np.minimum(kernel[np.ix_(query_ids, seen)], 1.0)
    n = min(len(seen), count)
    # Deterministic tie order for equal structural similarities.
    selected = np.argsort(-k, axis=1, kind="stable")[:, :n]
    neighbors = np.take_along_axis(k, selected, axis=1)
    w = softmax(neighbors / DESIGN["neighbor_temperature"], axis=1)
    row = np.arange(len(query_ids))
    equal = query_ids[:, None] == seen[selected]
    own = equal.any(axis=1)
    w[own] *= 1.0 - DESIGN["own_mass"]
    w += DESIGN["own_mass"] * equal
    return sparse.csr_matrix((w.ravel(), (np.repeat(row, n), selected.ravel())),
                             shape=(len(row), len(seen)))

def _estimates(y, mask, query, channels, pocket):
    if mask[query].any():
        raise ValueError("Training and query observations overlap")
    drugs = np.flatnonzero(mask.any(axis=1))
    targets = np.flatnonzero(mask.any(axis=0))
    if not len(drugs) or not len(targets):
        raise ValueError("No measured support in an inner episode")
    qd, di = np.unique(query[0], return_inverse=True)
    qt, ti = np.unique(query[1], return_inverse=True)
    active = mask[np.ix_(drugs, targets)]
    sub = y[np.ix_(drugs, targets)]
    mu = sub[active].mean()
    centered = np.where(active, sub-mu, 0.0)
    ridge = DESIGN["effects_ridge"]
    target_bias = np.zeros(len(targets))
    for _ in range(DESIGN["effects_iterations"]):
        drug_bias = ((centered-target_bias)*active).sum(1)/(active.sum(1)+ridge)
        target_bias = ((centered-drug_bias[:, None])*active).sum(0)/(active.sum(0)+ridge)
    residual = np.where(active, centered-drug_bias[:, None]-target_bias, 0.0)
    wd = [_neighbors(kernel, qd, drugs, DESIGN["drug_neighbors"]) for kernel in channels]
    wt = _neighbors(pocket, qt, targets, DESIGN["target_neighbors"])
    # Known entities have actual TRAIN main effects; absent entities use the
    # same structure-only main effect for both candidate models.
    row_offset = np.mean([mat @ drug_bias for mat in wd], axis=0)
    col_offset = wt @ target_bias
    retained_d = np.isin(qd, drugs)
    retained_t = np.isin(qt, targets)
    row_offset[retained_d] = drug_bias[np.searchsorted(drugs, qd[retained_d])]
    col_offset[retained_t] = target_bias[np.searchsorted(targets, qt[retained_t])]
    base = mu + row_offset[di] + col_offset[ti]
    smooth_y = np.ascontiguousarray((wt @ residual.T).T)
    smooth_mask = np.ascontiguousarray((wt @ active.T.astype(float)).T)
    estimates = []
    for matrix in wd:
        numerator = (matrix @ smooth_y)[di, ti]
        denominator = (matrix @ smooth_mask)[di, ti]
        estimates.append(base + numerator/(denominator+DESIGN["missing_mass"]))
    return np.column_stack(estimates)

def _pocket_basis(pocket, targets):
    train = pocket[np.ix_(targets, targets)]
    rank = min(DESIGN["pocket_rank"], len(targets))
    vals, vecs = eigh(train, subset_by_index=(len(targets)-rank, len(targets)-1))
    use = vals > 1e-8
    basis = (pocket[:, targets] @ vecs[:, use])/np.sqrt(vals[use])
    basis -= basis[targets].mean(axis=0)
    scales = np.maximum(basis[targets].std(axis=0), 1.e-4)
    return np.clip(basis/scales, -4., 4.)

def _learn(y, predictions, features, targets):
    """Fit softmax at target level; each OOF pair has one vote in MSE."""
    nfeatures, nchannel = features.shape[1], predictions.shape[1]
    scale = max(np.var(y), 1.e-5)
    reg = np.full((nfeatures, 1), DESIGN["slope_ridge"])
    reg[0] = DESIGN["intercept_ridge"]

    def objective(theta):
        coef = theta.reshape(nfeatures, nchannel)
        mix = softmax(features @ coef, axis=1)
        row_weight = mix[targets]
        fitted = np.sum(predictions * row_weight, axis=1)
        err = fitted-y
        loss = np.mean(err**2)/scale + np.sum(reg*coef**2)
        logits_grad = row_weight*(predictions-fitted[:, None])*err[:, None]
        sums = np.column_stack([np.bincount(targets, weights=logits_grad[:, k],
                                            minlength=len(features)) for k in range(nchannel)])
        grad = (2./(len(y)*scale))*(features.T @ sums) + 2.*reg*coef
        return loss, grad.ravel()

    fit = minimize(objective, np.zeros(nfeatures*nchannel), method="L-BFGS-B", jac=True,
                   options={"maxiter": DESIGN["optimizer_steps"], "ftol": 1.e-12, "gtol": 1.e-8})
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError("Softmax training failed: " + str(fit.message))
    coef = fit.x.reshape(nfeatures, nchannel)
    return softmax(features @ coef, axis=1), coef

def fit_predict(y, mask, query, channels, pocket, mode, seed=20261204):
    """Return full affinity predictions for both learners, and gate diagnostics."""
    if seed != DESIGN["seed"] or AXES_DESIGN["seed"] != seed or AXES_DESIGN["folds"] != DESIGN["inner_folds"]:
        raise ValueError("Unexpected training seed or episode count")
    if isinstance(channels, dict):
        channels = [channels[k] for k in CHANNELS]
    channels = tuple(np.asarray(k, dtype=float) for k in channels)
    pocket = np.asarray(pocket, dtype=float)
    y, mask = np.asarray(y, dtype=float), np.asarray(mask, dtype=bool)
    query = tuple(np.asarray(a, dtype=int) for a in query)
    if (y.shape != mask.shape or y.ndim != 2 or len(channels) != len(CHANNELS)
            or any(k.shape != (y.shape[0], y.shape[0]) for k in channels)
            or pocket.shape != (y.shape[1], y.shape[1]) or len(query) != 2
            or query[0].shape != query[1].shape or not len(query[0]) or mask[query].any()
            or not np.isfinite(y[mask]).all()
            or not all(np.isfinite(k).all() for k in (*channels, pocket))):
        raise ValueError("Invalid TRAIN support, kernels, or requested rows")
    y = np.where(mask, y, np.nan)
    forecast = np.full((*mask.shape, len(CHANNELS)), np.nan)
    episodes = 0
    for support, held in train_episodes(mask, mode):
        if np.isfinite(forecast[held]).any():
            raise ValueError("Duplicate OOF forecast")
        forecast[held] = _estimates(y, support, held, channels, pocket)
        episodes += 1
    if not np.array_equal(np.isfinite(forecast).all(axis=2), mask):
        raise ValueError("Incomplete cross-fitting")
    d, t = np.nonzero(mask)
    observed = np.unique(t)
    y_oof, held_predictions = y[d, t], forecast[d, t]
    f = np.column_stack((np.ones(y.shape[1]), _pocket_basis(pocket, observed)))
    query_estimates = _estimates(y, mask, query, channels, pocket)
    result = {"equal": query_estimates.mean(axis=1)}
    fitted = {"equal": dict(weights=[1.0/len(CHANNELS)]*len(CHANNELS),
                            oof_gate_training_mse=float(np.mean((y_oof-held_predictions.mean(1))**2)))}
    for name, features in (("common", f[:, :1]), ("pocket", f)):
        w, coef = _learn(y_oof, held_predictions, features, t)
        result[name] = (w[query[1]] * query_estimates).sum(axis=1)
        train_mix = (w[t]*held_predictions).sum(axis=1)
        fitted[name] = dict(coef=coef.tolist(), channel_order=list(CHANNELS),
                            train_weights_mean=w[observed].mean(0).tolist(),
                            train_weights_sd=w[observed].std(0).tolist(),
                            query_weights_sd=w[np.unique(query[1])].std(0).tolist(),
                            query_weights_range=np.ptp(w[np.unique(query[1])],axis=0).tolist(),
                            oof_gate_training_mse=float(np.mean((y_oof-train_mix)**2)))
    if not all(np.isfinite(v).all() for v in result.values()):
        raise RuntimeError("Nonfinite predictions")
    return result, dict(design=dict(DESIGN), gate=fitted, oof_rows=len(t),
                        inner_episodes=episodes, seen_drugs=len(np.unique(d)), seen_targets=len(observed),
                        query_mean_abs_difference=float(np.mean(np.abs(result["common"]-result["pocket"]))),
                        query_max_abs_difference=float(np.max(np.abs(result["common"]-result["pocket"]))))
