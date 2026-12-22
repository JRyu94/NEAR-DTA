import numpy as np

import torch

from rdkit import Chem

from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

SEED = 20261204

BOOST = dict(max_iter=200, learning_rate=.045, max_leaf_nodes=15, min_samples_leaf=45,
             max_bins=63, l2_regularization=5., early_stopping=False, random_state=SEED)

def chemical_descriptors(smiles):
    functions = (Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA, Descriptors.MolMR,
                 Lipinski.NumHDonors, Lipinski.NumHAcceptors, Lipinski.NumRotatableBonds,
                 Lipinski.NumAromaticRings, Lipinski.NumAliphaticRings, Lipinski.HeavyAtomCount,
                 rdMolDescriptors.CalcFractionCSP3, rdMolDescriptors.CalcNumHeteroatoms, Chem.GetFormalCharge)
    return np.asarray([[fn(mol) for fn in functions] for mol in map(Chem.MolFromSmiles, smiles)], dtype=np.float32)

def episodes(mask, mode):
    # Every TRAIN cell is a query exactly once. Both-cold episodes remove both query axes.
    rng = np.random.default_rng(SEED)
    d,t = np.nonzero(mask)
    dg = rng.permutation(mask.shape[0]) % 4
    tg = rng.permutation(mask.shape[1]) % 4
    pg = rng.permutation(len(d)) % 4
    for a in range(4):
        for b in (range(4) if mode == "cold_both" else (a,)):
            sup = mask.copy()
            if mode == "warm":
                take = pg == a
                sup[d[take],t[take]] = False
            elif mode == "cold_drug":
                take = dg[d] == a
                sup[dg==a,:] = False
            elif mode == "cold_target":
                take = tg[t] == b
                sup[:,tg==b] = False
            else:
                take = (dg[d] == a) & (tg[t] == b)
                sup[dg==a,:] = False
                sup[:,tg==b] = False
            if take.any():
                yield sup,(d[take],t[take])

def views(sim, query, seen, sharpness, device):
    cross = torch.as_tensor(sim[np.ix_(query,seen)], device=device, dtype=torch.float64)
    # Weights relative to the nearest measured entity; keep absolute distances as separate inputs.
    vmax = cross.max(1).values
    w = torch.exp(sharpness*(cross-vmax[:,None]))
    return w/w.sum(1,keepdim=True), vmax.cpu().numpy()

def make_features(inputs, chemical, y, support, idx, threshold, device):
    if support[idx].any():
        raise ValueError("Query is in its own support panel")
    sd, st = np.flatnonzero(support.any(1)), np.flatnonzero(support.any(0))
    qd, di = np.unique(idx[0],return_inverse=True)
    qt, ti = np.unique(idx[1],return_inverse=True)
    kd, dmax = views(inputs["kd"], qd, sd, 17, device)
    pharma, pmax = views(inputs["pharmacophore"], qd, sd, 11, device)
    kt, tmax = views(inputs["pocket"], qt, st, 22, device)
    dom, gmax = views(inputs["domain"], qt, st, 18, device)
    dd = torch.as_tensor(qd[:,None]==sd[None,:],device=device,dtype=kd.dtype)
    tt = torch.as_tensor(qt[:,None]==st[None,:],device=device,dtype=kd.dtype)
    uniform_d = torch.ones_like(kd)/len(sd)
    uniform_t = torch.ones_like(kt)/len(st)
    m = support[np.ix_(sd,st)]
    v = np.where(m,y[np.ix_(sd,st)]-threshold,0.)
    high = m & (v>0)
    low = m & ~high
    channels = torch.as_tensor(np.stack((m,high,low,np.where(high,v,0.),np.where(low,v,0.))),
                               dtype=kd.dtype,device=device)
    out=[chemical[idx[0]],np.column_stack((dmax[di],pmax[di],tmax[ti],gmax[ti]))]
    q=(torch.as_tensor(di,device=device),torch.as_tensor(ti,device=device))
    # Along each axis, across both axes, and broad drug/target binding propensities.
    for wd,wt in ((kd,tt),(pharma,tt),(dd,kt),(dd,dom),(kd,kt),(pharma,dom),
                  (dd,uniform_t),(kd,uniform_t),(pharma,uniform_t),(uniform_d,tt),(uniform_d,kt)):
        z=((wd @ channels) @ wt.T)[:,q[0],q[1]].cpu().numpy()
        arr=np.full((len(di),4),np.nan,dtype=np.float32)
        arr[:,0]=z[0]
        for col, numerator, denominator in ((1,1,0),(2,3,1),(3,4,2)):
            np.divide(z[numerator],z[denominator],out=arr[:,col],where=z[denominator]>1e-13)
        out.append(arr)
    return np.column_stack(out).astype(np.float32)

def strength(x,v,q):
    if np.ptp(v)<1e-10:
        return np.full(len(q),v[0]), dict(constant=float(v[0]))
    model=HistGradientBoostingRegressor(**BOOST).fit(x,v)
    return model.predict(q).clip(v.min(),v.max()), dict(estimator=model, bounds=(v.min(),v.max()))

def learn(inputs,y,mask,idx,dataset,mode,device):
    threshold=5. if dataset=="davis" else float(np.median(y[mask]))
    chemo=chemical_descriptors(inputs["drugs"])
    xx, yy = [], []
    visited=np.zeros_like(mask)
    for sup,rows in episodes(mask,mode):
        if visited[rows].any(): raise ValueError("Duplicate training episode")
        visited[rows]=True
        xx.append(make_features(inputs,chemo,y,sup,rows,threshold,device))
        yy.append(y[rows])
    if not np.array_equal(visited,mask):raise ValueError("Incomplete training exposure")
    x=np.vstack(xx)
    val=np.concatenate(yy)
    del xx
    q=make_features(inputs,chemo,y,mask,idx,threshold,device)
    high=val>threshold
    if min(high.sum(),(~high).sum())<45:raise ValueError("Not enough observations in both regimes")
    classifier=HistGradientBoostingClassifier(**BOOST).fit(x,high)
    prob=classifier.predict_proba(q)[:,1]
    upper, upper_head=strength(x[high],val[high],q)
    lower, lower_head=strength(x[~high],val[~high],q)
    raw=lower+prob*(upper-lower)
    # Twice the missed above-floor squared-error cost on the specified Davis new-drug task only.
    tilt=2. if dataset=="davis" and mode in ("cold_drug","cold_both") else 1.
    adjusted=tilt*prob/(1+(tilt-1)*prob)
    return dict(candidate=lower+adjusted*(upper-lower), ordinary=raw, probability=prob, upper=upper, lower=lower),dict(
        threshold=threshold,positive_weight=tilt,training_high=int(high.sum()),training_low=int((~high).sum()),
        training_rows=len(val),feature_count=x.shape[1],device=device), dict(classifier=classifier,upper=upper_head,lower=lower_head)
