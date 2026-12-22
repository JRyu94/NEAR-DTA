import numpy as np

from external_panel_fit import data_roles, partitions

def mse(y,p):
    return float(np.mean((y-p)**2))

def choose(dataset,mode,y,keys,previous,candidate):
    cal,confirm=partitions(keys,mode)
    cold=dataset=="davis" and mode in ("cold_drug","cold_both")
    upper=y>5
    if cold and (not upper[cal].any() or not upper[confirm].any()):
        raise ValueError("Empty above-floor validation subgroup")
    delta=candidate-previous
    def evaluate(keep,a):
        v=(previous+a*delta)[keep]; truth=y[keep]
        return dict(mse=mse(truth,v),mae=float(np.abs(truth-v).mean()),
                    above_mse=mse(truth[upper[keep]],v[upper[keep]]) if cold else None)
    base_cal=evaluate(cal,0.)
    options=[]
    for a in np.linspace(0.,1.,101):
        s=evaluate(cal,a)
        if not cold or s["mse"]<=1.02*base_cal["mse"]:
            loss=(s["mse"]+s["above_mse"])*.5 if cold else s["mse"]
            options.append((loss,float(a)))
    _,alpha=min(options)
    base=evaluate(confirm,0.)
    selected=evaluate(confirm,alpha)
    good=(selected["mse"]<=1.02*base["mse"] and selected["above_mse"]<base["above_mse"]
          if cold else selected["mse"]<base["mse"] and selected["mae"]<base["mae"])
    return dict(alpha=alpha if good else 0.,calibrated_alpha=alpha,accepted=bool(good and alpha>0),
                calibration_n=int(cal.sum()),confirmation_n=int(confirm.sum()),calibration_previous=base_cal,
                calibration_candidate=evaluate(cal,alpha),confirmation_previous=base,confirmation_candidate=selected)
