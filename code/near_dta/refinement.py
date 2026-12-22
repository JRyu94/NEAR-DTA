"""Fixed NEAR-DTA ensemble, structural selection and late residual operations.

Prediction vectors use validation rows first and any query rows last.
Only validation labels enter the selection functions. Intermediate refinements
and the generation of training-only held-out scores are external inputs.
"""
import hashlib

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .neighborhood import MODES, SEEDS


def _check(previous, truth, valid, mode, *others):
    if mode not in MODES:
        raise ValueError(f"Expected one of {MODES}")
    if not len(valid) or truth.shape != (len(valid),) or not np.isfinite(truth).all():
        raise ValueError("One finite response per validation key is required")
    if previous.ndim != 1 or len(previous) < len(valid):
        raise ValueError("Expected validation predictions first, followed by query rows")
    for x in (previous, *others):
        if x.shape != previous.shape or not np.isfinite(x).all():
            raise ValueError("Expected aligned finite prediction vectors")
    if any(len(pair) != 2 or not all(isinstance(k, str) for k in pair) for pair in valid):
        raise ValueError("Each validation key must contain two string identifiers")


def weights(values, y):
    """Fit simplex weights on aligned component vectors in dictionary order."""
    errors=np.column_stack(list(values.values()))-y[:,None]
    def objective(w):
        e=errors@w
        smooth=np.sqrt(e*e+.02**2)
        val=np.mean(e*e+.30*smooth)+.0005*w@w
        grad=errors.T@(2*e+.30*e/smooth)/len(y)+.001*w
        return val,grad
    n=errors.shape[1]
    result=minimize(objective,np.full(n,1./n),method='SLSQP',jac=True,bounds=[(0.,1.)]*n,
                  constraints=[dict(type='eq',fun=lambda w:w.sum()-1.,jac=lambda w:np.ones(n))],
                  options=dict(ftol=1e-11,maxiter=400))
    if not result.success:
        raise RuntimeError(result.message)
    w=result.x.clip(0.,1.)
    return w/w.sum()


def _scores(y, prediction):
    error = prediction - y
    return dict(n=len(y), mse=float(np.mean(error**2)), mae=float(np.mean(np.abs(error))))


SALT = "pocket-ligand-validation-20261204|"


def half(values,axis):
    unique = sorted(set(values),key=lambda k:(hashlib.sha256((SALT+axis+"|"+k).encode()).digest(),k))
    if len(unique) < 2:
        raise ValueError("Too few distinct validation entities")
    first = set(unique[:len(unique)//2])
    return np.array([k in first for k in values],dtype=bool)


def _select(y,previous,structure,keys,kind):
    if any(v.shape != (len(keys),) or not np.isfinite(v).all() for v in (y,previous,structure)):
        raise ValueError("Invalid ordered validation vectors")
    if kind == "cold_target":
        calibration = half([t for _,t in keys],"target")
        confirm = ~calibration
    else:
        drugs = half([d for d,_ in keys],"drug")
        calibration,confirm = drugs,~drugs
        if kind == "cold_both":
            targets = half([t for _,t in keys],"target")
            calibration,confirm = drugs & targets, (~drugs) & (~targets)
    if not calibration.any() or not confirm.any() or (calibration & confirm).any():
        raise ValueError("Empty or overlapping validation partitions")
    diff = structure - previous
    v = diff[calibration]
    ss = v@v
    alpha = float(np.clip(v@(y[calibration]-previous[calibration])/ss,0.,1.)) if ss > 0 else 0.
    fitted = previous + alpha*diff
    metrics = {}
    for name, keep in (("calibration",calibration),("confirmation",confirm),("all",np.ones(len(keys),bool))):
        metrics[name] = {model:_scores(y[keep],p[keep]) for model,p in
                         (("previous",previous),("structure",structure),("proposed",fitted))}
    c = metrics["confirmation"]
    accept = alpha > 0. and all(c["proposed"][k] < c["previous"][k] for k in ("mse","mae"))
    return dict(calibrated_alpha=alpha,alpha=alpha if accept else 0.,accepted=bool(accept),
                metrics=metrics,excluded_from_calibration_and_confirmation=int((~(calibration|confirm)).sum())), calibration,confirm


def partitions(valid, mode):
    if mode == "cold_target":
        c = half([t for _, t in valid], "target")
        return c, ~c
    d = half([d for d, _ in valid], "drug")
    if mode == "cold_both":
        t = half([t for _, t in valid], "target")
        return d & t, (~d) & (~t)
    return d, ~d


def fit_base(values, truth, valid, mode, *, kiba_predecessor=None):
    """Mix supplied components, optionally using the KIBA predecessor and safeguard.

    For KIBA pass the transfer-adjusted predecessor separately. The components
    dictionary must contain all other base predictions in their original order.
    """
    if not values:
        raise ValueError("Provide at least one component")
    components = dict(values)
    if kiba_predecessor is not None:
        if "previous" in components:
            raise ValueError("Provide the KIBA predecessor only once")
        components["previous"] = kiba_predecessor
    _check(next(iter(components.values())), truth, valid, mode, *components.values())
    n = len(valid)
    cal, _ = partitions(valid, mode)
    use = np.ones(n, bool) if kiba_predecessor is not None else cal
    if not use.any():
        raise ValueError("Empty calibration subset")
    with threadpool_limits(limits=1):
        w = weights({k: v[:n][use] for k, v in components.items()}, truth[use])
        mixture = np.column_stack(list(components.values())) @ w
    anchor, fraction = mixture, 1.
    if kiba_predecessor is not None:
        limits = _scores(truth, kiba_predecessor[:n])
        for fraction in np.linspace(1., 0., 101):
            anchor = kiba_predecessor + fraction * (mixture - kiba_predecessor)
            metrics = _scores(truth, anchor[:n])
            if all(metrics[k] <= limits[k] + 1.e-12 for k in ("mse", "mae")):
                break
    return anchor, dict(components=list(components), weights=w.tolist(), fraction=float(fraction))


def select_structural(previous, structure, truth, valid, mode):
    """Apply the early structural blend to all rows using validation labels only."""
    _check(previous, truth, valid, mode, structure)
    n = len(valid)
    rule, _, _ = _select(truth, previous[:n], structure[:n], valid, mode)
    base, direct = previous.astype(float), structure.astype(float)
    result = base + rule["alpha"] * (direct - base) if rule["accepted"] else base
    return result, rule


def _features(kernel, seen, rank, seed):
    kernel = np.asarray(kernel)
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1] or not np.isfinite(kernel).all():
        raise ValueError("Expected a finite square Gram matrix")
    if not np.allclose(kernel, kernel.T, rtol=2.e-5, atol=2.e-6):
        raise ValueError("Asymmetric structural kernel")
    k = np.asarray(kernel[:, seen], dtype=float)
    diag = np.asarray(kernel.diagonal(), dtype=float)
    if np.any(diag <= 0):
        raise ValueError("Nonpositive structural kernel diagonal")
    k = k / np.sqrt(diag[:, None] * diag[seen][None, :])
    mean = k.mean(axis=1)
    grand = mean[seen].mean()
    length = np.sqrt(np.maximum(1. - 2. * mean + grand, 1.e-12))
    centered = (k - mean[:, None] - mean[seen] + grand) / (length[:, None] * length[seen])
    rng = np.random.RandomState(seed)
    landmarks = np.sort(rng.choice(len(seen), min(len(seen), 256), replace=False))
    cross = centered[:, landmarks]
    train = cross[seen[landmarks]]
    eig, axes = eigh((train + train.T) * .5, check_finite=False)
    keep = np.flatnonzero(eig > max(1.e-9, eig[-1] * 1.e-9))[-rank:]
    if not len(keep):
        return np.empty((len(kernel), 0))
    feat = cross @ (axes[:, keep] / np.sqrt(eig[keep]))
    feat -= feat[seen].mean(axis=0)
    mean_power = np.sum(feat[seen] ** 2) / len(seen)
    return np.ascontiguousarray(feat / np.sqrt(max(mean_power, 1.e-12)))


DESIGN = dict(rank=16, pair_rank=8, ridge=8., overlap="role-aware half split",
              id_scale=.7, chemical_scale=1., score_by_axis_scale=.55, pair_scale=.9,
              score_clip=3., seed=411204, solver_tolerance=1.e-7)


def _id_features(x, width):
    n = len(x)
    return sparse.csr_matrix((np.full(n, DESIGN["id_scale"]), (np.arange(n), x)), shape=(n, width))


def predict_corrections(fit_indices, fit_y, fit_previous, query_indices, query_previous, kd, kt, *, seed=20261204):
    """Fit only on the supplied rows. Both candidates see the same baseline scores and label rows."""
    if seed not in SEEDS:
        raise ValueError(f"Expected one of {SEEDS}")
    basis_seed = 411204 + (seed - SEEDS[0]) * 17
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
    d = _features(kd, np.unique(fit_indices[:, 0]), DESIGN["rank"], basis_seed)[rows]
    t = _features(kt, np.unique(fit_indices[:, 1]), DESIGN["rank"], basis_seed + 1)[cols]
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


def validation_parts(keys,mode):
    def divide(axis):
        labels = np.asarray([str(k[axis]) for k in keys])
        units = sorted(set(labels),key=lambda k:hashlib.sha256(("axes-cal-v1|"+str(axis)+"|"+k).encode()).digest())
        if len(units)<2:
            raise ValueError("Insufficient distinct validation entities")
        return np.isin(labels,units[:len(units)//2])
    if mode=="cold_target":
        cal = divide(1)
        return cal,~cal
    drug = divide(0)
    if mode=="cold_both":
        target = divide(1)
        return drug & target, ~drug & ~target
    return drug,~drug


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


METRICS = ("mse", "mae")


def row_losses(y, predictions):
    error = predictions - y
    values = np.column_stack((error ** 2, np.abs(error)))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite losses")
    return values


def metrics(loss):
    return dict(zip(METRICS, map(float, loss.mean(0))))


def _choose_train(previous, predicted, truth, valid, mode):
    # Use the same CAL/confirmation split definitions as the calibration study.
    n = len(valid)
    cal, confirm = calibration_parts(valid, mode)
    deltas = np.stack([predicted[a] - previous for a in ("additive", "conditional")])
    x = deltas[:, :n][:, cal]
    z = float(np.sum(x*x))
    alpha = float(np.clip(np.sum(x*(truth[cal] - previous[:n][cal])) / z, 0., 1.)) if z else 0.
    arms = dict(previous=previous, **{a: previous + alpha * delta for a, delta in zip(("additive", "conditional"), deltas)})
    def scores(mask):
        return {a: metrics(row_losses(truth[mask], pred[:n][mask])) for a, pred in arms.items()}
    c, h = scores(cal), scores(confirm)
    best = min(c, key=lambda a: c[a]["mse"])
    choice = best if h[best]["mse"] < h["previous"]["mse"] and h[best]["mae"] <= h["previous"]["mae"] else "previous"
    arms["selected"] = arms[choice]
    return {a: pred[n:] for a,pred in arms.items()}, dict(chosen=choice, cal_choice=best, alpha=alpha,
               n_cal=int(cal.sum()), n_confirm=int(confirm.sum()), calibration=c, confirmation=h)


def select_late(previous, predicted, truth, valid, mode):
    """Select a scaled correction from complete additive and conditional forecasts.

    The returned alpha field is the shared candidate multiplier from the original
    selector. beta is the applied multiplier, zero if confirmation rejected it.
    """
    _check(previous, truth, valid, mode, predicted["additive"], predicted["conditional"])
    cal, confirm = calibration_parts(valid, mode)
    if not cal.any() or not confirm.any() or (cal & confirm).any():
        raise ValueError("Empty or overlapping validation partitions")
    selected, report = _choose_train(previous, predicted, truth, valid, mode)
    name = report["chosen"]
    beta = report["alpha"] if name != "previous" else 0.
    result = previous.copy() if name == "previous" else previous + beta * (predicted[name] - previous)
    np.testing.assert_array_equal(result[len(valid):], selected["selected"])
    return result, dict(report, beta=beta)
