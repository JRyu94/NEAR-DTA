import math

import numpy as np

METRICS = ("mse", "mae")

def row_losses(y, predictions):
    error = predictions - y
    values = np.column_stack((error ** 2, np.abs(error)))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite losses")
    return values

def metrics(loss):
    return dict(zip(METRICS, map(float, loss.mean(0))))

def verify_metrics(values, archived):
    for key, expected in archived.items():
        if not math.isclose(values[key], expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Archived {key} does not reproduce from source rows")
