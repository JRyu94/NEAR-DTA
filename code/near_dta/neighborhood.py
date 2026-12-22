"""NEAR-DTA neighborhood predictor and five fixed interventions for one support set."""
from collections.abc import Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ._features import features as _features
from .masking import pair_episodes


MODES = ("warm", "cold_drug", "cold_target", "cold_both")
SEEDS = (20261204, 20261205, 20261206)
ARMS = ("intact", "drug", "target", "joint", "pocket", "mean")
_OMIT = {
    "drug": np.r_[38:52, 80:94],
    "target": np.r_[52:80, 94:108],
    "joint": np.arange(108, 112),
}


def _mask(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype.kind != "b" or not mask.any():
        raise ValueError("mask must be a nonempty 2D Boolean support with observations")
    return mask


def _inputs(kd, kt, y, mask, idx):
    """Check caller-supplied axes and support without accessing held-out responses."""
    mask = _mask(mask)
    d, t = mask.shape
    y = np.asarray(y)
    if y.shape != mask.shape or y.dtype.kind != "f" or not np.isfinite(y[mask]).all():
        raise ValueError("y must match mask and contain finite floating-point responses on support")
    if not isinstance(kt, Mapping) or not {"pocket", "domain"}.issubset(kt):
        raise ValueError("kt must supply pocket and domain similarities")
    kd = np.asarray(kd)
    kt = {name: np.asarray(kt[name]) for name in ("pocket", "domain")}
    for name, mat, n in (("drug", kd, d), ("pocket", kt["pocket"], t), ("domain", kt["domain"], t)):
        if mat.shape != (n, n) or mat.dtype.kind != "f" or not np.isfinite(mat).all():
            raise ValueError(f"{name} similarity must be a finite floating-point matrix of shape {(n, n)}")
    if not isinstance(idx, tuple) or len(idx) != 2:
        raise ValueError("idx must be a pair of index vectors")
    rows, cols = map(np.asarray, idx)
    if rows.ndim != 1 or rows.shape != cols.shape or not rows.size:
        raise ValueError("Query indices must have matching positive lengths")
    for axis, n in ((rows, d), (cols, t)):
        if axis.dtype.kind not in "iu" or np.any(axis < 0) or np.any(axis >= n):
            raise ValueError("Query indices must be integers within the panel")
    if mask[rows, cols].any():
        raise ValueError("A query cell is in its own support")
    return kd, kt, y, mask, (rows, cols)


def features(kd, kt, y, mask, idx):
    """Return one float32 row of 112 features per query, with NaNs for missing summaries.

    kd is a drug similarity matrix. kt holds target similarities under pocket
    and domain. y and mask are drug-by-target arrays. idx is (drug_ids, target_ids).
    """
    with threadpool_limits(limits=1):
        return _features(*_inputs(kd, kt, y, mask, idx))


def training_episodes(mask, kind):
    """Yield four (support, withheld_indices) pairs for one outer training mask.

    For cold_both, only cells whose two group numbers match become training
    examples. Each support excludes both axes of the respective group.
    """
    if kind not in MODES:
        raise ValueError(f"Unknown exposure. Use one of {MODES}")
    mask = _mask(mask)
    rng = np.random.default_rng(20261204)
    d, t = mask.shape
    row_groups = rng.permutation(d) % 4
    col_groups = rng.permutation(t) % 4
    rows, cols = np.nonzero(mask)
    pair_groups = rng.permutation(len(rows)) % 4
    for group in range(4):
        if kind == "warm":
            take = pair_groups == group
            support = mask.copy()
            support[rows[take], cols[take]] = False
        elif kind == "cold_drug":
            take = row_groups[rows] == group
            support = mask & (row_groups != group)[:, None]
        elif kind == "cold_target":
            take = col_groups[cols] == group
            support = mask & (col_groups != group)[None, :]
        else:
            take = (row_groups[rows] == group) & (col_groups[cols] == group)
            support = mask & (row_groups != group)[:, None] & (col_groups != group)[None, :]
        if not support.any():
            raise ValueError(f"Episode {group} has no support")
        yield support, (rows[take], cols[take])


def _matrices(kd, kt, y, mask, idx, kind, pair_control=False):
    xx, yy = [], []
    episodes = training_episodes(mask, kind)
    if pair_control:
        episodes = pair_episodes(episodes, mask, 18012026)
    for support, q in episodes:
        xx.append(_features(kd, kt, y, support, q))
        yy.append(y[q])
    labels = np.concatenate(yy)
    if not len(labels):
        raise ValueError("No withheld training examples across the four episodes")
    return np.concatenate(xx), labels, _features(kd, kt, y, mask, idx)


def _fit(x, labels, query, seed):
    if seed not in SEEDS:
        raise ValueError(f"Choose a registered seed from {SEEDS}")
    reg = HistGradientBoostingRegressor(
        max_iter=250, max_leaf_nodes=31, min_samples_leaf=30, learning_rate=.065,
        l2_regularization=2., early_stopping=False, random_state=seed,
    )
    reg.fit(x, labels)
    if reg.n_iter_ != 250:
        raise RuntimeError("Incomplete boosting run")
    return reg.predict(query)


def fit_predict(kd, kt, y, mask, idx, kind, *, seed=20261204, pair_control=False):
    """Fit the intact tree and predict responses in the supplied query order."""
    with threadpool_limits(limits=1):
        args = _inputs(kd, kt, y, mask, idx)
        return _fit(*_matrices(*args, kind, pair_control), seed)


def fit_variants(kd, kt, y, mask, idx, kind, *, seed=20261204):
    """Return predictions from the intact component and all five interventions.

    Provide the same support and query arrays as for fit_predict. Only this
    neighborhood component is fitted. Subsequent ensemble fits are out of scope.
    """
    with threadpool_limits(limits=1):
        kd, kt, y, mask, idx = _inputs(kd, kt, y, mask, idx)
        x, labels, query = _matrices(kd, kt, y, mask, idx, kind)
        out = {"intact": _fit(x, labels, query, seed)}
        for name, omit in _OMIT.items():
            if np.isnan(x[:, omit]).all() and np.isnan(query[:, omit]).all():
                out[name] = out["intact"].copy()
                continue
            keep = np.setdiff1d(np.arange(112), omit)
            out[name] = _fit(
                np.ascontiguousarray(x[:, keep]), labels,
                np.ascontiguousarray(query[:, keep]), seed,
            )

        # Replace pocket similarity everywhere, including anchors and joint retrieval.
        domain_only = {"domain": kt["domain"], "pocket": kt["domain"]}
        xp, yp, qp = _matrices(kd, domain_only, y, mask, idx, kind)
        if not np.array_equal(labels, yp):
            raise RuntimeError("Training example order changed during the pocket intervention")
        out["pocket"] = _fit(xp, labels, qp, seed)
        out["mean"] = np.nan_to_num(query[:, 108].astype(float), nan=float(y[mask].mean()))
        if any(p.shape != (len(idx[0]),) or not np.isfinite(p).all() for p in out.values()):
            raise RuntimeError("An intervention returned invalid predictions")
        return out
