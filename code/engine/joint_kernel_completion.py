import numpy as np

from scipy.linalg import eigh, svd

DESIGN = dict(
    drug_rank=80, target_rank=48, landmarks=256, seed=1241,
    drug_id=.18, target_id=.18, drug_constant=.35, target_constant=.35,
    ridge=.30, metric_mix=.50, max_singular_gain=3.,
    cg_rtol=1.e-7, cg_maxiter=2000, dtype="float64",
    basis="TRAIN-centered, normalized structural Gram; up to 256 TRAIN landmarks; "
          "positive Nystrom eigenfeatures recentered on TRAIN and scaled to mean squared norm one",
    update="One SVD of the TRAIN dual's structure-by-structure coefficient matrix. "
           "Each axis metric mixes the identity with clipped relative singular values. "
           "Preserve average squared feature norm on TRAIN. Refit with the identical mask and ridge.",
)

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
    landmarks = np.sort(rng.choice(len(seen), min(len(seen), DESIGN["landmarks"]), replace=False))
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
