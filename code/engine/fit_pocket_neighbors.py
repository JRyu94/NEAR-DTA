import numpy as np

from panel_axes_model import validation_parts

ALPHAS = (.25, .5, .75, 1.)

def choose(previous, raw, valid_truth, valid_keys, mode):
    previous = np.asarray(previous, dtype=float)
    truth = np.asarray(valid_truth, dtype=float)
    n = len(truth)
    cal, confirm = validation_parts(valid_keys, mode)
    if len(valid_keys) != n or not cal.any() or not confirm.any() or (cal & confirm).any():
        raise ValueError("Incomplete validation partitions")
    if any(np.shape(raw[k]) != previous.shape or not np.isfinite(raw[k]).all() for k in ("equal", "common", "pocket")):
        raise ValueError("Invalid raw prediction")
    steps = {k:raw[k]-raw["equal"] for k in ("common","pocket")}
    def loss(x, rows):
        err = x[:n][rows]-truth[rows]
        return dict(mse=float(np.mean(err**2)), mae=float(np.mean(abs(err))))
    def joint_loss(a):
        return np.mean([loss(previous+a*delta,cal)["mse"] for delta in steps.values()])
    alpha = min(ALPHAS, key=joint_loss)
    preds = dict(previous=previous)
    for k, delta in steps.items():
        preds[k] = previous + alpha*delta
    cal_scores = {k:loss(v,cal) for k,v in preds.items()}
    confirm_scores = {k:loss(v,confirm) for k,v in preds.items()}
    arm = min(cal_scores, key=lambda k:cal_scores[k]["mse"])
    candidate, baseline = confirm_scores[arm], confirm_scores["previous"]
    use = candidate["mse"] < baseline["mse"] and candidate["mae"] <= baseline["mae"]
    selected = arm if use else "previous"
    preds["selected"] = preds[selected]
    preds.update({name+"_raw":v for name,v in raw.items()})
    return preds, dict(alpha=alpha, calibration_arm=arm, selected_arm=selected,
                       n_cal=int(cal.sum()), n_confirm=int(confirm.sum()), cal_scores=cal_scores,
                       confirm_scores=confirm_scores)
