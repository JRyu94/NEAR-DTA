"""Training-only pair controls used in the cold 2 x 2 mask experiment."""
import numpy as np

SETTINGS = ("pair", "feature", "error", "both")


def policies(mode, arm, masking):
    if masking not in SETTINGS:
        raise ValueError("Unknown masking scheme")
    if masking != "both" and (mode == "warm" or arm != "intact"):
        raise ValueError("Pair controls are defined only for intact cold runs. Reuse warm.")
    return masking in ("pair", "error"), masking in ("pair", "feature")


def permutation(pool, eligible, seed):
    """Permute within eligible and ineligible groups, once for all episodes."""
    pool = np.asarray(pool, dtype=int)
    eligible = np.asarray(eligible, dtype=int)
    if (not len(pool) or len(np.unique(pool)) != len(pool)
            or len(np.unique(eligible)) != len(eligible) or not np.isin(eligible, pool).all()):
        raise ValueError("Invalid or repeated rows in the training pool")
    perm = np.arange(int(pool.max()) + 1)
    rng = np.random.default_rng(seed)
    for group in (np.sort(eligible), np.setdiff1d(pool, eligible)):
        perm[group] = rng.permutation(group)
    return perm


def pair_episodes(episodes, mask, seed):
    """Keep train/query sizes and shared support pattern, shuffling cells."""
    flat = np.flatnonzero(mask)
    rows = [(np.flatnonzero(s), np.ravel_multi_index(q, mask.shape)) for s, q in episodes]
    perm = permutation(flat, np.concatenate([q for _, q in rows]), seed)
    for s, q in rows:
        if not mask.flat[s].all() or np.intersect1d(s, q).size:
            raise ValueError("Invalid training episode")
        support = np.zeros_like(mask)
        support.flat[perm[s]] = True
        yield support, np.unravel_index(np.sort(perm[q]), mask.shape)


def pair_replay(episodes, n):
    """Permute training, calibration, held and omitted rows together."""
    perm = permutation(np.arange(n), np.concatenate([r[2] for r in episodes]), 18022026)
    for episode in episodes:
        rows = np.concatenate(episode)
        if np.unique(rows).size != rows.size or (rows < 0).any() or (rows >= n).any():
            raise ValueError("Invalid internal role partition")
        yield tuple(np.sort(perm[r]) for r in episode)
