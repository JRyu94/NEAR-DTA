import numpy as np

import conditional_residual_readout as model

from transfer_score import metrics, row_losses, verify_metrics

def choose_train(previous, predicted, truth, valid, mode):
    # Use the same CAL/confirmation split definitions as the calibration study.
    n = len(valid)
    cal, confirm = model.calibration_parts(valid, mode)
    deltas = np.stack([predicted[a] - previous for a in ("additive", "conditional")])
    x = deltas[:, :n][:, cal]
    z = float(np.sum(x*x))
    alpha = float(np.clip(np.sum(x*(truth[cal] - previous[:n][cal])) / z, 0., 1.)) if z else 0.
    arms = dict(previous=previous, **{a: previous + alpha * delta for a, delta in zip(("additive", "conditional"), deltas)})
    def scores(mask):
        return {a: metrics(row_losses(truth[mask], pred[:n][mask])) for a, pred in arms.items()}
    c, h = scores(cal), scores(confirm)
    best = min(c, key=lambda a: c[a]["mse"])
    choice = best if h[best]["mse"] < h["previous"]["mse"] and h[best]["mae"] <= h["previous"]["mae"] else "previous"
    arms["selected"] = arms[choice]
    return {a: pred[n:] for a,pred in arms.items()}, dict(chosen=choice, cal_choice=best, alpha=alpha,
               n_cal=int(cal.sum()), n_confirm=int(confirm.sum()), calibration=c, confirmation=h)
