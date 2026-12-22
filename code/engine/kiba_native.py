import numpy as np

_CHEM = ("warm", "cold_drug")

def _check(ok, msg):
    if not ok:
        raise ValueError("KIBA native: " + msg)

def _chemical(io_model, chem, y, mask, idx, device):
    """cold_profile_study.train with an explicit device and non-TRAIN values masked."""
    _check(not mask[idx].any(), "chemical holdout overlap")
    masked = np.where(mask, y, np.nan)
    preds = io_model.kernel.fit_predict(chem["gram"], masked, mask, device)
    preds["neural"] = io_model.neural.fit_predict(chem["bits"], masked, mask, device)
    d, t = idx
    sim = np.zeros(len(d), dtype=np.float64)
    for j in np.unique(t):
        observed = np.flatnonzero(mask[:, j])
        if observed.size:
            sim[t == j] = chem["morgan"][np.ix_(d[t == j], observed)].max(1)
    return np.column_stack([preds[k][idx] for k in io_model.ARMS]), sim

def native_compute(ep, desc, split, mode, device, bank, legacy, *, pair_control=False):
    """Native KIBA anchor, direct prediction, masked refits and weights."""
    from fit_pocket_residual import projection
    _check(mode == legacy["mode"], "geometry split")
    y, mask, idx, valid, test, truth = ep.data_roles(desc, split, mode)
    n = len(valid)
    for axis, axis_mode in enumerate(("cold_drug", "cold_target")):
        if mode in (axis_mode, "cold_both"):
            _check(not {x[axis] for x in valid}.intersection(x[axis] for x in test), "shared cold entity")
    cal, confirm = ep.partitions(valid, mode)
    kd, kt = desc["kd"], {k: desc[k] for k in ("domain", "pocket")}
    panel = ep.panel
    previous = np.r_[legacy["valid"], legacy["test"]]
    chem_log = None
    chemical = None
    if mode in _CHEM:
        io_model = panel.io
        # four_split_profile uses lexicographically ordered target IDs.
        native_targets = sorted({t for _, t, _ in split["train"]} | {t for _, t in test})
        ti = {t: i for i, t in enumerate(desc["targets"])}
        cols = np.asarray([ti[t] for t in native_targets])
        _check(np.array_equal(cols, np.sort(cols)), "native target order")
        yy, mm = y[:, cols], mask[:, cols]
        groups = np.asarray([io_model.role(s) for s in desc["drugs"]])
        tune = np.nonzero(mm & (groups == 0)[:, None])
        p, sim = _chemical(io_model, legacy["chem"], yy, mm & (groups >= 2)[:, None], tune, device)
        cw = io_model.weights(yy[tune], p, sim)
        chem_log = dict(weights=cw, tune_rows=len(sim), seed=io_model.neural.CONFIG["seed"])

        def chemical(values, observed, query):
            q = query[0], np.searchsorted(cols, query[1])
            _check(np.array_equal(cols[q[1]], query[1]), "query target mismatch")
            p, sim = _chemical(io_model, legacy["chem"], values[:, cols], observed[:, cols], q, device)
            return io_model.mix(p, sim, cw), np.where(sim >= .4, .15, .40)

        chem, g = chemical(y, mask, idx)
        previous = (1. - g) * chem + g * previous

    # Original inner transfer coefficients are learned using TRAIN only.
    inner, held = panel.parent.inner_split(y, desc["drugs"], desc["targets"], mode)
    tnames = ["domain_sequence", "domain_profile", "pocket_sequence", "pocket_profile", "latent", "neighbor"]
    if mode in _CHEM:
        tnames.append("chemical")
    fitted = bank(kd, kt, np.where(inner, y, np.nan), inner, held, mode)
    tw = panel.parent.blend({k: fitted[k] for k in tnames}, y[held])
    values = bank(kd, kt, y, mask, idx, mode)
    stack = np.column_stack([values[k] for k in tnames]) @ tw
    corr = stack[:n] - previous[:n]
    rho = float(np.clip((np.mean(corr * (truth - previous[:n])) + .002 * .75) /
                        (np.mean(corr ** 2) + .002), 0., 1.))
    transfer = dict(components=tnames, inner_weights=tw.tolist(), transfer_weight=rho)
    predecessor = previous + rho * (stack - previous)
    values = dict(values, previous=predecessor)
    w = panel.weights({k: v[:n] for k, v in values.items()}, truth)
    mixture = np.column_stack(list(values.values())) @ w
    limits = panel.io.scores(truth, predecessor[:n])
    for fraction in np.linspace(1., 0., 101):
        anchor = predecessor + fraction * (mixture - predecessor)
        metrics = panel.io.scores(truth, anchor[:n])
        if all(metrics[k] <= limits[k] + 1.e-12 for k in ("mse", "mae")):
            break
    weights = dict(components=list(values), weights=w.tolist(), fraction=float(fraction))
    omitted = []

    def refit(inner_y, inner_mask, q):
        # The historical query concatenated held rows and VALID. No VALID labels enter this fit.
        query = tuple(np.r_[a, b[:n]] for a, b in zip(q, idx))
        _check(not inner_mask[query].any() and np.array_equal(np.isfinite(inner_y), inner_mask), "OOF role")
        components = bank(kd, kt, inner_y, inner_mask, query, mode)
        ch = chemical(inner_y, inner_mask, query) if chemical is not None else None
        estimate, mass = projection(components, weights, transfer, ch)
        h = len(q[0])
        omitted.append([float(f(mass[:h])) for f in (np.min, np.mean, np.max)])
        return estimate[:h]

    oof, audit = ep.residual.crossfit(y, mask, mode, desc["drugs"], desc["targets"], refit,
                                     pair_control=pair_control)
    _check(len(audit["folds"]) == (4 if mode == "cold_both" else 2), "OOF fold count")
    audit.update(geometry_excluded_min_mean_max=omitted, geometry_checkpoint=legacy["checkpoint"],
                 native_split=legacy["split_sha256"], supervised_predecessor=True,
                 base_weights="native full validation", chemistry=chem_log, transfer=transfer)
    lk = {k: desc[k] for k in ep.direct.CHEMISTRY}
    pk = dict(kt, geometry=desc["geometry"])
    direct = ep.structure.fit_predict(lk, pk, y, mask, idx, device)
    return anchor, direct, oof, weights
