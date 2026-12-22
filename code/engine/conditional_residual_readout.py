import hashlib

import numpy as np

from scipy import sparse

from sklearn.linear_model import Ridge

from threadpoolctl import threadpool_limits

from joint_kernel_completion import _features

from panel_axes_model import validation_parts

DESIGN = dict(rank=16, pair_rank=8, ridge=8., overlap="role-aware half split",
              id_scale=.7, chemical_scale=1., score_by_axis_scale=.55, pair_scale=.9,
              score_clip=3., seed=411204, solver_tolerance=1.e-7)

def _units(keys, axis):
    values = [str(row[axis]) if axis is not None else str(tuple(map(str, row))) for row in keys]
    uniq = sorted(set(values), key=lambda v: hashlib.sha256(("resid-v1|" + v).encode()).digest())
    ids = {v: i % 2 for i, v in enumerate(uniq)}
    return np.array([ids[v] for v in values])

def calibration_parts(keys, mode):
    if mode not in ("warm", "cold_drug", "cold_target", "cold_both"):
        raise ValueError("Unknown benchmark role")
    if mode == "warm":
        group = _units(keys, None)
        return group == 0, group == 1
    return validation_parts(keys, mode)

def _id_features(x, width):
    n = len(x)
    return sparse.csr_matrix((np.full(n, DESIGN["id_scale"]), (np.arange(n), x)), shape=(n, width))

def predict_corrections(fit_indices, fit_y, fit_previous, query_indices, query_previous, kd, kt):
    """Fit only on the supplied rows. Both candidates see the same baseline scores and label rows."""
    fit_y, fit_previous, query_previous = map(lambda a: np.asarray(a, dtype=float),
                                              (fit_y, fit_previous, query_previous))
    if len(fit_y) != len(fit_indices) or fit_y.shape != fit_previous.shape or query_previous.shape != (len(query_indices),):
        raise ValueError("Inconsistent residual input")
    if not all(np.isfinite(v).all() for v in (fit_y, fit_previous, query_previous)):
        raise ValueError("Nonfinite residual input")
    if not len(fit_indices):
        return {k: query_previous.copy() for k in ("additive", "conditional")}
    ids = np.vstack((fit_indices, query_indices))
    n = len(fit_y)
    rows, cols = ids.T
    d = _features(kd, np.unique(fit_indices[:, 0]), DESIGN["rank"], DESIGN["seed"])[rows]
    t = _features(kt, np.unique(fit_indices[:, 1]), DESIGN["rank"], DESIGN["seed"] + 1)[cols]
    scale = max(float(fit_previous.std()), .15)
    z = np.clip((np.r_[fit_previous, query_previous] - fit_previous.mean()) / scale,
                -DESIGN["score_clip"], DESIGN["score_clip"])
    hinges = np.maximum(z[:, None] - np.array([-1., 0., 1.]), 0.)
    ids_d = _id_features(rows, len(kd))
    ids_t = _id_features(cols, len(kt))
    features = sparse.hstack((np.column_stack((np.ones(len(z)), z, hinges, d, t)), ids_d, ids_t), format="csr")
    rank = DESIGN["pair_rank"]
    # _features orders retained eigenvalues from smallest to largest.
    prod = (d[:, -rank:, None] * t[:, None, -rank:]).reshape(len(z), -1)
    extra = np.column_stack((DESIGN["score_by_axis_scale"] * z[:, None] * np.column_stack((d, t)),
                             DESIGN["pair_scale"] * prod))
    residual = fit_y - fit_previous
    result = {}
    with threadpool_limits(limits=1):
        for arm in ("additive", "conditional"):
            if arm == "conditional":
                features = sparse.hstack((features, extra, ids_d.multiply(.55*z[:, None]),
                                          ids_t.multiply(.55*z[:, None])), format="csr")
            reg = Ridge(alpha=DESIGN["ridge"], fit_intercept=False, solver="lsqr",
                        max_iter=1500, tol=DESIGN["solver_tolerance"])
            reg.fit(features[:n], residual)
            if int(np.max(reg.n_iter_)) >= 1500:
                raise RuntimeError("Residual fit did not converge")
            result[arm] = query_previous + reg.predict(features[n:])
    return result
