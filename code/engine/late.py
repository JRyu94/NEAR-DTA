from fit_binding_regimes import choose as occ_choice

import hashlib

import numpy as np

import binding_regimes as occurrence

import external_panel_fit as ep

import fit_native_panel_axes as native

import fit_pocket_neighbors as pocket_run

import panel_axes_model as axes

import pocket_neighbor_gate as pocket

import replay_full_incumbent_train as replay

import tail_specificity as states

POLICY = 'metz'

UNESTIMABLE = frozenset(('Event calibration requires both labels',
                          'Empty above-floor validation subgroup',
                          'No high or low TRAIN examples', 'Non-distinct response strata'))

def _vector(a, n):
    result = np.asarray(a, dtype='f8')
    if result.shape != (n,) or not np.isfinite(result).all():
        raise ValueError('Invalid prediction vector')
    return result

def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<f8').tobytes()).hexdigest()

def _to_joint(desc, roles, mode, base, device):
    y, mask, query, valid, test, truth = roles
    n = len(valid)
    previous = _vector(base, n + len(test))
    raw, _, _ = occurrence.learn(desc, y, mask, query, POLICY, mode, device)
    s1 = occ_choice(POLICY, mode, truth, valid, previous[:n], raw['candidate'][:n])
    v1 = (previous + s1['calibrated_alpha'] * (raw['candidate'] - previous)
          if s1['accepted'] else previous.copy())
    raw, info, _ = states.learn(desc, y, mask, query, POLICY, mode, device)
    v2, s2 = states.decision(raw, v1, truth, valid, POLICY, mode, info['strong_threshold'])
    kd = .5 * (desc['kd'] + desc['extra_ligand'])
    kt = .5 * (desc['pocket'] + desc['extra_target'])
    descriptors = native.descriptors(tuple(desc['drugs']))
    raw, _ = axes.fit_predict(y, mask, query, kd, kt, descriptors, mode)
    v3, s3 = axes.select_axes(raw, truth, valid, POLICY, mode, incumbent=v2['prediction'])
    raw, _ = pocket.fit_predict(y, mask, query, desc, desc['pocket'], mode)
    v4, s4 = pocket_run.choose(v3, raw, truth, valid, mode)
    return _vector(v4["selected"], len(previous)), dict(
        occurrence=s1, tail=s2, axes=s3, pocket=s4,
        hashes={str(i): _digest(a) for i, a in enumerate(
            (previous, v1, v2["prediction"], v3, v4["selected"]))})

def _oof(desc, train, mask, mode, device, pair_control=False):
    # prepare_incumbent_replay_roles.py indexes outer TRAIN in caller order.
    di = {x: i for i, x in enumerate(desc['drugs'])}
    ti = {x: i for i, x in enumerate(desc['targets'])}
    d, t = np.asarray([(di[x], ti[z]) for x, z, _ in train], dtype=np.int32).T
    inverse = np.full(mask.shape, -1, dtype=np.int32)
    inverse[d, t] = np.arange(len(d))
    fold = np.full(len(train), -1, dtype=np.int32)
    permitted = []
    for i, (support, held) in enumerate(axes.train_episodes(mask, mode)):
        ix = inverse[held]
        if (ix < 0).any() or (fold[ix] != -1).any() or support[held].any() or (support & ~mask).any():
            raise ValueError('Invalid cross-fit TRAIN episode')
        fold[ix] = i
        permitted.append(support[d, t])
    if (fold < 0).any():
        raise ValueError('Incomplete TRAIN episode assignment')
    del inverse
    out = np.full(len(d), np.nan)
    audit = []
    refit = desc['v0_refit']
    episodes = [replay.internal_roles(mode, i, d, t, permitted, fold) for i in range(len(permitted))]
    if pair_control:
        from near_dta.masking import pair_replay
        episodes = pair_replay(episodes, len(d))
    for ids in episodes:
        pseudo, record = replay.role_audit(train, ids)
        _, v, held, _ = ids
        audit.append(record)
        if not len(held):
            record['excluded'] = 'No matching held rows'
            continue
        try:
            roles = ep.data_roles(desc, pseudo, mode, internal_pair_control=pair_control)
            if mode == 'warm':
                inner_folds = [len(q[0]) for _,q in ep.residual.folds(
                    roles[1], mode, desc['drugs'], desc['targets'])]
                if not inner_folds:
                    record['excluded'] = 'No doubly exposed inner pair for the residual refit'
                    continue
            pred0 = refit(desc, pseudo, mode, device, internal_pair_control=pair_control)
            pred, stages = _to_joint(desc, roles, mode, pred0, device)
        except ValueError as exc:
            if str(exc) not in UNESTIMABLE:
                raise
            record['excluded'] = str(exc)
            continue
        out[held] = pred[len(v):]
        record['hashes'] = stages['hashes']
    valid = np.flatnonzero(np.isfinite(out))
    if not len(valid) and not all(r.get('excluded') for r in audit):
        raise ValueError('Unexpected empty replay')
    return np.column_stack((d[valid], t[valid])), out[valid], audit
