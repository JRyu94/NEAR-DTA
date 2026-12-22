"""Numerical core for NEAR-DTA. Preserve the original operation order and dtypes."""
import numpy as np


def axis_features(sim, support, values, counts, query, output):
    """Summarize measured neighbors along one axis, preserving query order."""
    qi, qj = query
    features = np.full((len(qi), 14), np.nan, dtype=np.float32)
    for j in np.unique(qj):
        batch = np.flatnonzero(qj == j)
        rows = np.flatnonzero(support[:, j])
        if not len(rows):
            continue
        sims = sim[np.ix_(qi[batch], rows)]
        k = min(8, len(rows))
        # Stable ordering fixes ties for exact chemical or profile similarities.
        idx = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        ss = np.take_along_axis(sims, idx, axis=1)
        labels = values[rows[idx], j]
        feats = features[batch].copy()
        feats[:, :4] = ss[:, [min(i, k - 1) for i in (0, 1, 3, 7)]]
        feats[:, 4:8] = labels[:, [min(i, k - 1) for i in (0, 1, 3, 7)]]
        for end, col in ((3, 8), (8, 10)):
            w = np.exp((ss[:, :end] - ss[:, :1]) * 14.)
            w /= w.sum(axis=1, keepdims=True)
            avg = (w * labels[:, :end]).sum(1)
            feats[:, col] = avg
            feats[:, col + 1] = np.sqrt(
                (w * (labels[:, :end] - avg[:, None]) ** 2).sum(1)
            )
        feats[:, 12] = np.log1p(counts[rows[idx[:, 0]]])
        feats[:, 13] = np.mean(values[rows, j])
        features[batch] = feats
    output.append(features)


def descriptive(y, mask, axis):
    count = mask.sum(axis)
    denom = count.clip(1)
    mean = y.sum(axis) / denom
    std = np.sqrt(np.maximum(0., (y * y).sum(axis) / denom - mean ** 2))
    return np.column_stack([
        np.log1p(count),
        np.where(count, mean, np.nan),
        np.where(count, std, np.nan),
    ])


def affinity_similarity(values, mask):
    # Adjusted cosine with shrinkage for limited common support.
    present = mask.astype(np.float32)
    values = values.astype(np.float32)
    shared = present @ present.T
    second = (values * values) @ present.T
    return ((values @ values.T) / np.sqrt(np.maximum(second * second.T, 1e-8))) * (
        shared / (shared + 6.)
    )


def features(kd, kt, y, mask, idx):
    if mask[idx].any():
        raise ValueError("A query cell is in its own support")
    measured = np.where(mask, y, 0.)
    rows, cols = idx
    ds, ts = descriptive(measured, mask, 1), descriptive(measured, mask, 0)
    out = [ds[rows], ts[cols]]

    # Anchors sample the ordered, observed indices. Small panels repeat anchors.
    for matrix, ids, counts in (
        (kd, rows, mask.sum(1)),
        (kt["pocket"], cols, mask.sum(0)),
    ):
        seen = np.flatnonzero(counts)
        anchors = seen[np.linspace(0, len(seen) - 1, 16, dtype=int)]
        out.append(matrix[np.ix_(ids, anchors)])

    residual_d = np.where(mask, y - np.nan_to_num(ts[:, 1])[None, :], 0.)
    residual_t = np.where(mask, y - np.nan_to_num(ds[:, 1])[:, None], 0.)
    axis_features(kd, mask, measured, mask.sum(1), idx, out)
    axis_features(kt["pocket"], mask.T, measured.T, mask.sum(0), (cols, rows), out)
    axis_features(kt["domain"], mask.T, measured.T, mask.sum(0), (cols, rows), out)
    emp_d = affinity_similarity(residual_d, mask)
    emp_t = affinity_similarity(residual_t.T, mask.T)
    axis_features(.6 * emp_d + .4 * kd, mask, measured, mask.sum(1), idx, out)
    axis_features(
        .6 * emp_t + .4 * kt["pocket"], mask.T, measured.T, mask.sum(0),
        (cols, rows), out,
    )

    # The joint neighborhood is computed for every query, including warm pairs.
    seen_d, seen_t = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    nd = seen_d[np.argsort(-kd[:, seen_d], axis=1, kind="stable")[:, :12]]
    nt = seen_t[np.argsort(-kt["pocket"][:, seen_t], axis=1, kind="stable")[:, :8]]
    cross = np.full((len(rows), 4), np.nan)
    for start in range(0, len(rows), 1024):
        batch = slice(start, start + 1024)
        ri, ci = rows[batch], cols[batch]
        rd, tc = nd[ri], nt[ci]
        sim = kd[ri[:, None], rd][:, :, None] * kt["pocket"][ci[:, None], tc][:, None, :]
        sel = mask[rd[:, :, None], tc[:, None, :]]
        support = measured[rd[:, :, None], tc[:, None, :]]
        w = np.exp(15. * (sim - 1.)) * sel
        total = w.sum((1, 2))
        avg = (w * support).sum((1, 2)) / total.clip(1e-15)
        cross[batch, 0] = np.where(total > 0, avg, np.nan)
        cross[batch, 1] = sel.sum((1, 2))
        cross[batch, 2] = np.where(sel, sim, 0.).max((1, 2))
        cross[batch, 3] = np.where(
            total > 0,
            np.sqrt(
                (w * (support - avg[:, None, None]) ** 2).sum((1, 2))
                / total.clip(1e-15)
            ),
            np.nan,
        )
    out.append(cross)
    return np.column_stack(out).astype(np.float32)
