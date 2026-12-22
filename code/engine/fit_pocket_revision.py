import hashlib

import numpy as np

import panel_refine as base

io = base.io

CHEMISTRY = ("circular", "pharmacophore", "topology")

SALT = "pocket-ligand-validation-20261204|"

def half(values,axis):
    unique = sorted(set(values),key=lambda k:(hashlib.sha256((SALT+axis+"|"+k).encode()).digest(),k))
    if len(unique) < 2:
        raise ValueError("Too few distinct validation entities")
    first = set(unique[:len(unique)//2])
    return np.array([k in first for k in values],dtype=bool)

def select(y,previous,structure,keys,kind):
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
        metrics[name] = {model:io.scores(y[keep],p[keep]) for model,p in
                         (("previous",previous),("structure",structure),("proposed",fitted))}
    c = metrics["confirmation"]
    accept = alpha > 0. and all(c["proposed"][k] < c["previous"][k] for k in ("mse","mae"))
    return dict(calibrated_alpha=alpha,alpha=alpha if accept else 0.,accepted=bool(accept),
                metrics=metrics,excluded_from_calibration_and_confirmation=int((~(calibration|confirm)).sum())), calibration,confirm
