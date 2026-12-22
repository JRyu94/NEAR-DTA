import hashlib

import numpy as np

from scipy.linalg import cho_factor, cho_solve, eigh

from scipy.spatial.distance import cdist

DESIGN = dict(seed=20261204, folds=3, base_ridge=.45, observed_blend=.25,
              impute_iterations=5, correction_ridge=1., target_rank=40, rivals=6,
              blends=[.25,.5,.75,1.], protected_mse_tolerance=.05)

def ridge_map(kernel, seen, penalty, observed_blend=0.):
    train = kernel[np.ix_(seen, seen)]
    for extra in (0., .1, 1.):
        try:
            factor = cho_factor(train + (penalty+extra)*np.eye(len(seen)), lower=True)
            break
        except np.linalg.LinAlgError:
            if extra == 1.:
                raise
    mapping = cho_solve(factor, kernel[:,seen].T).T
    mapping[seen] *= 1.-observed_blend
    mapping[seen, np.arange(len(seen))] += observed_blend
    return mapping

def panel_base(y, mask, rows, kd, kt):
    if mask[rows].any():
        raise ValueError("Query is present in training support")
    ds, ts = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    active = mask[np.ix_(ds,ts)]
    observed = y[np.ix_(ds,ts)]
    mu = observed[active].mean()
    values = np.where(active, observed-mu, 0.)
    bd, bt = np.zeros(len(ds)), np.zeros(len(ts))
    for _ in range(8):
        bd = ((values-bt[None,:])*active).sum(1)/(active.sum(1)+2.)
        bt = ((values-bd[:,None])*active).sum(0)/(active.sum(0)+2.)
    wd = ridge_map(kd, ds, DESIGN["base_ridge"], DESIGN["observed_blend"])
    wt = ridge_map(kt, ts, DESIGN["base_ridge"], DESIGN["observed_blend"])
    residual = values - bd[:,None] - bt[None,:]
    filled = np.where(active,residual,0.)
    if not active.all():
        sd, st = wd[ds], wt[ts]
        for _ in range(DESIGN["impute_iterations"]):
            fitted = sd @ filled @ st.T
            filled = np.where(active,residual,fitted)
    qd, di = np.unique(rows[0],return_inverse=True)
    qt, ti = np.unique(rows[1],return_inverse=True)
    interaction = wd[qd] @ filled @ wt[qt].T
    return mu + (wd[qd] @ bd)[di] + (wt[qt] @ bt)[ti] + interaction[di,ti]

def train_episodes(mask, mode):
    rng = np.random.RandomState(DESIGN["seed"])
    d,t = np.nonzero(mask)
    folds = DESIGN["folds"]
    def assign(ids):
        assignment = np.zeros(len(ids),dtype=int)
        active = np.flatnonzero(ids)
        assignment[rng.permutation(active)] = np.arange(len(active)) % folds
        return assignment
    dg, tg = assign(mask.any(1)), assign(mask.any(0))
    pg = rng.permutation(len(d)) % folds
    for a in range(folds):
        for b in (range(folds) if mode=="cold_both" else (a,)):
            sup = mask.copy()
            if mode=="warm":
                take = pg==a
                sup[d[take],t[take]] = False
            elif mode=="cold_drug":
                take = dg[d]==a
                sup[dg==a,:] = False
            elif mode=="cold_target":
                take = tg[t]==b
                sup[:,tg==b] = False
            elif mode=="cold_both":
                take = (dg[d]==a)&(tg[t]==b)
                sup[dg==a,:] = False
                sup[:,tg==b] = False
            else:
                raise ValueError(mode)
            if take.any():
                yield sup,(d[take],t[take])

def panel_residual_mean(errors, mask):
    # Standardize to the uniform reference distribution of measured TRAIN targets.
    # For dense rectangular panels this equals each drug's ordinary mean.
    means = np.zeros(mask.shape[0])
    target_offsets = np.zeros(mask.shape[1])
    for _ in range(12):
        means = ((errors-target_offsets[None,:])*mask).sum(1)/mask.sum(1)
        target_offsets = ((errors-means[:,None])*mask).sum(0)/(mask.sum(0)+5.)
        target_offsets -= target_offsets.mean()
    return ((errors-target_offsets[None,:])*mask).sum(1)/mask.sum(1)

def contrast_profiles(y, errors, mask, basis):
    # A different target of the same drug is the comparator. Subtracting the
    # out-of-fold base contrast makes this a correction to its selectivity.
    nd, rank = mask.shape[0], basis.shape[1]
    coef = np.zeros((nd, rank))
    rng = np.random.RandomState(DESIGN["seed"]+1)
    for i in range(nd):
        obs = np.flatnonzero(mask[i])
        if len(obs)<2:
            continue
        ordered = rng.permutation(obs)
        count = min(len(obs)-1,DESIGN["rivals"])
        offsets = np.linspace(1,len(obs)-1,count,dtype=int)
        left = np.tile(ordered,count)
        right = np.concatenate([np.roll(ordered,k) for k in offsets])
        x = basis[left] - basis[right]
        target = errors[i,left] - errors[i,right]
        weights = 1. + np.minimum(np.abs(y[i,left]-y[i,right]),2.)
        xtw = x.T*weights
        gram = xtw @ x
        gram.flat[::rank+1] += 1.5 + .004*len(left)
        coef[i] = cho_solve(cho_factor(gram,lower=True),xtw @ target)
    return coef

def fit_predict(y,mask,query,drug_kernel,target_kernel,drug_desc,mode):
    y = np.asarray(y,dtype=np.float64)
    mask = np.asarray(mask,dtype=bool)
    query = tuple(np.asarray(a,dtype=int) for a in query)
    if mask.shape!=y.shape or not np.isfinite(y[mask]).all() or mask[query].any():
        raise ValueError("Invalid masked panel or query")
    # Remove all labels outside the nominated support before any calculation.
    y = np.where(mask,y,np.nan)
    kd, kt = (np.asarray(k,dtype=np.float64) for k in (drug_kernel,target_kernel))
    ds, ts = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if kd.shape!=(len(y),len(y)) or kt.shape!=(y.shape[1],y.shape[1]):
        raise ValueError("Kernel axis mismatch")
    base = panel_base(y,mask,query,kd,kt)
    oof = np.full(y.shape,np.nan)
    for support, held in train_episodes(mask,mode):
        if np.isfinite(oof[held]).any():
            raise ValueError("Duplicate crossfit label")
        oof[held] = panel_base(y,support,held,kd,kt)
    if not np.array_equal(np.isfinite(oof),mask):
        raise ValueError("TRAIN episode coverage mismatch")
    sub = np.ix_(ds,ts)
    seen = mask[sub]
    errors = np.where(seen,y[sub]-oof[sub],0.)
    means = panel_residual_mean(errors,seen)
    desc = np.asarray(drug_desc,dtype=np.float64)
    standardized = (desc-desc[ds].mean(0))/np.maximum(desc[ds].std(0),.1)
    phys = np.exp(-.5*cdist(standardized,standardized,"sqeuclidean")/desc.shape[1])
    chem = .6*kd+.4*phys
    drug_map = ridge_map(chem,ds,DESIGN["correction_ridge"])
    n = seen.sum(1)
    # The drug's own measured panel is available in warm and cold-target.
    # An unseen drug always uses the structure-only map.
    own = n/(n+20.)
    drug_map[ds] *= 1.-own[:,None]
    drug_map[ds,np.arange(len(ds))] += own
    center = means.mean()
    offset = (center + drug_map @ (means-center))[query[0]]
    train = kt[np.ix_(ts,ts)]
    rank = min(DESIGN["target_rank"],len(ts))
    ev, vec = eigh(train,subset_by_index=(len(ts)-rank,len(ts)-1))
    keep = ev>1e-7
    rep = (kt[:,ts] @ vec[:,keep])/np.sqrt(ev[keep])
    rep -= rep[ts].mean(0)
    profiles = contrast_profiles(y[sub],errors,seen,rep[ts])
    common = profiles.mean(0)
    coef = common + drug_map @ (profiles-common)
    select = np.einsum("ij,ij->i",coef[query[0]],rep[query[1]])
    raw = dict(base=base,offset=base+offset,population=base+center,
               selectivity=base+select,combined=base+offset+select)
    if not all(np.isfinite(a).all() for a in raw.values()):
        raise ValueError("Nonfinite model forecast")
    return raw,dict(train_rows=int(mask.sum()),train_drugs=len(ds),train_targets=len(ts),
                    oof_rmse=float(np.sqrt(np.mean(errors[seen]**2))),
                    drug_residual_sd=float(np.std(means)),target_rank=int(keep.sum()),
                    train_drug_means_sha256=hashlib.sha256(means.astype("<f8").tobytes()).hexdigest(),
                    panel_center_max_abs=float(np.abs(rep[ts].mean(0)).max()))

def validation_parts(keys,mode):
    def divide(axis):
        labels = np.asarray([str(k[axis]) for k in keys])
        units = sorted(set(labels),key=lambda k:hashlib.sha256(("axes-cal-v1|"+str(axis)+"|"+k).encode()).digest())
        if len(units)<2:
            raise ValueError("Insufficient distinct validation entities")
        return np.isin(labels,units[:len(units)//2])
    if mode=="cold_target":
        cal = divide(1)
        return cal,~cal
    drug = divide(0)
    if mode=="cold_both":
        target = divide(1)
        return drug & target, ~drug & ~target
    return drug,~drug

def select_axes(raw,valid_y,valid_keys,dataset,mode,incumbent=None):
    y = np.asarray(valid_y,dtype=float)
    refname = "base" if incumbent is None else "incumbent"
    ref = raw["base"] if incumbent is None else np.asarray(incumbent)
    arms = dict(raw)
    if incumbent is not None:
        arms.update({"transfer_"+k:ref+(raw[k]-raw["base"]) for k in ("offset","selectivity","combined")})
    cal, check = validation_parts(valid_keys,mode)
    if not cal.any() or not check.any() or (cal&check).any():
        raise ValueError("Empty or overlapping validation sets")
    axis = 1 if mode=="cold_target" else 0
    units = np.asarray([str(row[axis]) for row in valid_keys])
    def measure(pred,rows):
        err = pred[:len(y)][rows]-y[rows]
        _,group = np.unique(units[rows],return_inverse=True)
        mean = np.bincount(group,weights=err)/np.bincount(group)
        squared = err**2
        out = dict(mse=float(squared.mean()),mae=float(np.abs(err).mean()),
                   mean_bias_mse=float((mean**2).mean()),within_mse=float(((err-mean[group])**2).mean()))
        if dataset.lower()=="davis":
            floor = np.isclose(y[rows],5,rtol=0,atol=1e-5)
            for k,g in (("floor",floor),("middle",~floor&(y[rows]<7)),("strong",y[rows]>=7)):
                if g.sum()>=10:
                    out[k]=float(squared[g].mean())
        return out
    def objective(trial,base):
        return sum(w*trial[k]/max(base[k],.005) for w,k in ((.65,"mse"),(.20,"mean_bias_mse"),(.15,"within_mse")))
    def passes(trial,base):
        return trial["mse"]<base["mse"] and all(trial[k]<=base[k]*(1+DESIGN["protected_mse_tolerance"])
            for k in ("floor","middle") if k in base) and objective(trial,base)<1.
    original = measure(ref,cal)
    best = (1.,refname,0.)
    for arm,values in arms.items():
        if arm==refname:
            continue
        for a in DESIGN["blends"]:
            score = measure(ref+a*(values-ref),cal)
            if passes(score,original):
                best = min(best,(objective(score,original),arm,a))
    _,arm,a = best
    proposed = ref if not a else ref+a*(arms[arm]-ref)
    old_check,new_check = measure(ref,check),measure(proposed,check)
    accept = bool(a and passes(new_check,old_check))
    choice = dict(arm=arm if accept else refname,alpha=a if accept else 0.,reference=refname,accepted=accept,
                  calibration_arm=arm,calibration_alpha=a,calibration=dict(n=int(cal.sum()),reference=original,proposed=measure(proposed,cal)),
                  confirmation=dict(n=int(check.sum()),reference=old_check,proposed=new_check))
    return proposed if accept else ref.copy(),choice
