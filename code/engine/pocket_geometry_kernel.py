import numpy as np

GROUPS = ("AVILM", "FYW", "STNQ", "KRH", "DE", "C", "GP", "X")

AA_ORDER = "ACDEFGHIKLMNPQRSTVWYX"

TYPE_ID = np.array([next(i for i, g in enumerate(GROUPS) if aa in g) for aa in AA_ORDER])

CENTERS = np.arange(2.0, 31.0, 2.0)

def descriptor(coords, residue_type, region, confidence):
    """Square-rooted, unit-normalized distance histogram over typed residue pairs."""
    n = len(coords)
    if (coords.shape != (n, 3) or not np.isfinite(coords).all()
            or not np.isin(region, [0, 1, 2]).all()
            or not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1))):
        raise ValueError("Invalid pocket geometry")
    i, j = np.triu_indices(n, 1)
    include = (region[i] == 0) | (region[j] == 0) | ((region[i] == 1) & (region[j] == 1))
    i, j = i[include], j[include]
    distance = np.linalg.norm(coords[i] - coords[j], axis=1)
    radial = np.exp(-0.5 * ((distance[:, None] - CENTERS) / 1.5) ** 2)
    radial *= (confidence[i] * confidence[j])[:, None]
    n_types = len(GROUPS)
    chem = np.minimum(residue_type[i], residue_type[j]) * n_types + np.maximum(residue_type[i], residue_type[j])
    subregion = np.minimum(region[i], region[j]) * 3 + np.maximum(region[i], region[j])
    hist = np.zeros((9 * n_types ** 2, len(CENTERS)))
    np.add.at(hist, subregion * n_types ** 2 + chem, radial)
    descriptor = np.sqrt(hist.ravel())
    norm = np.linalg.norm(descriptor)
    if norm <= 0:
        raise ValueError("No measurable core or extension geometry")
    return descriptor / norm
