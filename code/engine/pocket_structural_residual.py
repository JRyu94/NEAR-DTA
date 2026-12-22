import hashlib

import numpy as np

KINDS = ("warm", "cold_drug", "cold_target", "cold_both")

SALT = b"pocket-affinity-residual-oof-v1\0"

def _membership(mask):
    result = np.asarray(mask)
    if result.ndim != 2 or result.dtype != np.bool_ or not result.any():
        raise ValueError("Expected a populated Boolean outer-training matrix")
    return result

def _half(keys, axis):
    """Assign a balanced, identity-stable half using only observed training keys."""
    def digest(parts):
        h = hashlib.sha256(SALT + axis.encode())
        for part in parts:
            raw = str(part).encode()
            h.update(len(raw).to_bytes(4, "little"))
            h.update(raw)
        return h.digest()
    hashes = [digest(key) for key in keys]
    order = sorted(range(len(keys)), key=lambda i:(hashes[i],keys[i]))
    assignment = np.empty(len(keys), dtype=np.int8)
    assignment[order] = np.arange(len(order)) % 2
    return assignment

def _axis_groups(active, identities, axis):
    indices = np.flatnonzero(active)
    group = np.full(len(active), -1, dtype=np.int8)
    group[indices] = _half([(str(identities[i]),) for i in indices], axis)
    return group

def folds(train_mask, kind, drug_ids, target_ids):
    """Yield (inner TRAIN, inner query indices) with exact requested axis exposure.

    Warm holds pairs; cold-drug and cold-target hold entity groups. Double cold
    holds each of the four Cartesian quadrants and fits only its opposite
    quadrant. A cell whose required seen partner lacks any inner TRAIN
    observation is omitted rather than silently changing its exposure.
    """
    outer = _membership(train_mask)
    if (kind not in KINDS or (len(drug_ids),len(target_ids)) != outer.shape or
            len(set(drug_ids)) != len(drug_ids) or len(set(target_ids)) != len(target_ids)):
        raise ValueError("Invalid exposure mode or repeated entity roster")
    rd,rt = np.nonzero(outer)
    if kind == "warm":
        pair_group = _half([(str(drug_ids[d]),str(target_ids[t])) for d,t in zip(rd,rt)], "pair")
        groups = [(i,None) for i in range(2)]
    else:
        dg = _axis_groups(outer.any(1),drug_ids,"drug")
        tg = _axis_groups(outer.any(0),target_ids,"target")
        groups = ([(i,j) for i in range(2) for j in range(2)] if kind == "cold_both"
                  else [(i,None) for i in range(2)])
    for first,second in groups:
        if kind == "warm":
            query = pair_group == first
            inner = outer.copy()
            inner[rd[query], rt[query]] = False
        elif kind == "cold_drug":
            query = dg[rd] == first
            inner = outer & (dg!=first)[:,None]
        elif kind == "cold_target":
            query = tg[rt] == first
            inner = outer & (tg!=first)[None,:]
        else:
            query = (dg[rd]==first) & (tg[rt]==second)
            inner = outer & (dg!=first)[:,None] & (tg!=second)[None,:]
        r,t = rd[query],rt[query]
        seen_d,seen_t = inner.any(1),inner.any(0)
        eligible = ((seen_d[r] == (kind in ("warm","cold_target"))) &
                    (seen_t[t] == (kind in ("warm","cold_drug"))))
        r,t = r[eligible],t[eligible]
        if not len(r) or not inner.any():
            continue
        if (inner[r,t].any() or np.any(inner & ~outer) or not outer[r,t].all() or
                (kind in ("cold_drug","cold_both") and inner[np.unique(r)].any()) or
                (kind in ("cold_target","cold_both") and inner[:,np.unique(t)].any())):
            raise RuntimeError("Inner training pair/entity leakage")
        yield inner,(r,t)

def _hash_mask(mask):
    return hashlib.sha256(np.packbits(mask.ravel()).tobytes()).hexdigest()

def crossfit(y, train_mask, kind, drug_ids, target_ids, predictor, *, pair_control=False):
    """Return [D,T] OOF predictions and an audit; non-eligible cells remain NaN.

    predictor(inner_y, inner_mask, held_idx) must return forecasts in held_idx
    order. Its sole supplied label matrix has NaNs on all other cells, including
    excluded rows and columns.
    """
    outer = _membership(train_mask)
    if np.shape(y) != outer.shape or not np.isfinite(y[outer]).all():
        raise ValueError("Invalid TRAIN affinities")
    oof = np.full(outer.shape, np.nan)
    receipts = []
    episodes = folds(outer,kind,drug_ids,target_ids)
    if pair_control:
        from near_dta.masking import pair_episodes
        episodes = pair_episodes(episodes, outer, 18022026)
    for j,(inner,idx) in enumerate(episodes):
        inner_y = np.full(outer.shape,np.nan)
        inner_y[inner] = y[inner]
        if np.isfinite(oof[idx]).any() or np.isfinite(inner_y[idx]).any():
            raise RuntimeError("Duplicate OOF rows or unmasked query affinity")
        forecast = np.asarray(predictor(inner_y,inner,idx), dtype=float)
        if forecast.shape != idx[0].shape or not np.isfinite(forecast).all():
            raise ValueError("Invalid inner-fold forecast")
        oof[idx] = forecast
        receipts.append(dict(fold=j, train=int(inner.sum()), query=len(forecast),
                             train_drugs=int(inner.any(1).sum()),train_targets=int(inner.any(0).sum()),
                             query_drugs=len(np.unique(idx[0])),query_targets=len(np.unique(idx[1])),
                             train_mask_sha256=_hash_mask(inner),
                             query_index_sha256=hashlib.sha256(np.stack(idx).astype("<i8").tobytes()).hexdigest()))
    covered = np.isfinite(oof)
    if not covered.any() or (covered & ~outer).any():
        raise ValueError("No eligible out-of-fold training labels")
    audit = dict(kind=kind, outer_train=int(outer.sum()), covered_train=int(covered.sum()),
                 omitted_train=int((outer&~covered).sum()), folds=receipts,
                 coverage_mask_sha256=_hash_mask(covered))
    return oof,audit
