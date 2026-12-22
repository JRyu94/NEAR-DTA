import numpy as np

import fit_pocket_revision as direct

import panel_refine as panel

import pocket_ligand_joint as structure

import pocket_structural_residual as residual

def data_roles(roster, split, mode, *, internal_pair_control=False):
    di = {d: i for i, d in enumerate(roster["drugs"])}
    ti = {t: i for i, t in enumerate(roster["targets"])}
    y = np.full((len(di), len(ti)), np.nan)
    for d, t, v in split["train"]:
        y[di[d], ti[t]] = v
    mask = np.isfinite(y)
    if int(mask.sum()) != len(split["train"]):
        raise ValueError("TRAIN is nonfinite or contains repeated cells")
    valid = [(d, t) for d, t, _ in split["valid"]]
    test = [tuple(k) for k in split["test"]]
    keys = valid + test
    if (not valid or not test or any(len(k) != 2 for k in test)
            or len(set(keys)) != len(keys)):
        raise ValueError("Invalid validation or ID-only TEST roster")
    idx = np.array([(di[d], ti[t]) for d, t in keys], dtype=int).T
    idx = tuple(idx)
    wrong_exposure = (np.any(mask.any(1)[idx[0]] != (mode in ("warm", "cold_target")))
                      or np.any(mask.any(0)[idx[1]] != (mode in ("warm", "cold_drug"))))
    # A permuted inner TRAIN replay deliberately mixes exposures. Even there,
    # every query must be distinct and disjoint from its fitting observations.
    if mask[idx].any() or (wrong_exposure and not internal_pair_control):
        raise ValueError(f"Observed training pair or wrong drug/target exposure in {mode}")
    truth = np.array([v for _, _, v in split["valid"]], dtype=float)
    if not np.isfinite(truth).all():
        raise ValueError("VALID is nonfinite")
    return y, mask, idx, valid, test, truth

def partitions(valid, mode):
    if mode == "cold_target":
        c = direct.half([t for _, t in valid], "target")
        return c, ~c
    d = direct.half([d for d, _ in valid], "drug")
    if mode == "cold_both":
        t = direct.half([t for _, t in valid], "target")
        return d & t, (~d) & (~t)
    return d, ~d
