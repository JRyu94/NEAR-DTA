import numpy as np

import torch

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from sklearn.metrics import precision_recall_curve

from binding_regimes import chemical_descriptors, episodes, strength

from external_panel_fit import partitions

DESIGN=dict(seed=20261204, boost_steps=200, neighbors=12, local_ridge=.075,
            thresholds="Davis: floor 5 and strong >=7. Others: lower TRAIN tercile and upper 85th percentile.",
            features="4-way held-axis episodes; 16 crossed blocks for cold-both. Three-bin neighbor frequencies, class strengths, locally reconstructed drug-target contrasts and continuous structural features.",
            readout="Direct residual around an additive TRAIN estimate plus expectation of three separate conditional strengths, equal weights. On new Davis drugs use upper strength for high-confidence strong calls and floor shrinkage on high floor confidence. Blend ambiguous rows equally with prior.",
            detection="Set binary event cut by maximum calibration F1 with highest threshold on ties. Never use test labels for thresholding. Auxiliary alerts use this cut and are scored separately from point predictions.",
            adoption="Davis new drugs: equal-weight relative floor, >=7, and all-row calibration MSE; +/- confirmation safeguards in source. Other splits optimize equal-weight row and held-entity macro MSE, constrained by both row MSE/MAE on confirmation. No retuning on terminal scores.")

BOOST=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=32,
           max_bins=63,l2_regularization=6.,early_stopping=False,random_state=DESIGN["seed"])

def weights(kernel, query, seen, device):
    """Local convex averaging and a regularized affine reconstruction from the same neighbors."""
    subset=torch.as_tensor(kernel[np.ix_(query,seen)],device=device,dtype=torch.float64)
    local=torch.as_tensor(kernel[np.ix_(seen,seen)],device=device,dtype=torch.float64)
    n=min(len(seen),DESIGN["neighbors"])
    ix=torch.argsort(subset,dim=1,descending=True,stable=True)[:,:n]
    sim=subset.gather(1,ix)
    gap=(sim[:,:1]-sim[:,-1:]).clamp_min(.02)
    prob=torch.softmax(3.*(sim-sim[:,:1])/gap,dim=1)
    mat=local[ix[:,:,None],ix[:,None,:]].clone()
    mat.diagonal(dim1=1,dim2=2).add_(DESIGN["local_ridge"])
    # Minimum RKHS reconstruction error subject to sum(weights)=1.
    rhs=torch.stack((sim,torch.ones_like(sim)),dim=-1)
    sol=torch.linalg.solve(mat,rhs)
    k,u=sol[:,:,0],sol[:,:,1]
    signed=k+u*((1.-k.sum(1))/u.sum(1))[:,None]
    pos=torch.zeros_like(subset).scatter_(1,ix,prob)
    aff=torch.zeros_like(subset).scatter_(1,ix,signed)
    return pos,aff,sim[:,0].cpu().numpy()

def features(inp, descriptors, y, mask, idx, bounds, device):
    if mask[idx].any():raise ValueError("Query measurement appears in its own support")
    sd,st=np.flatnonzero(mask.any(1)),np.flatnonzero(mask.any(0))
    qd,di=np.unique(idx[0],return_inverse=True)
    qt,ti=np.unique(idx[1],return_inverse=True)
    q=(torch.as_tensor(di,device=device),torch.as_tensor(ti,device=device))
    kd,ld,ds=weights(inp["extra_ligand"],qd,sd,device)
    kt,lt,ts=weights(inp["extra_target"],qt,st,device)
    kc,lc,cs=weights(inp["kd"],qd,sd,device)
    kp,lp,ps=weights(inp["pocket"],qt,st,device)
    def tensor(z):return torch.as_tensor(z,device=device,dtype=torch.float64)
    ed=tensor(qd[:,None]==sd[None,:])
    et=tensor(qt[:,None]==st[None,:])
    measured=mask[np.ix_(sd,st)]
    v=np.where(measured,y[np.ix_(sd,st)],0.)
    low=measured&(v<=bounds[0])
    high=measured&(v>=bounds[1])
    mid=measured&~(high|low)
    chans=tensor(np.stack((measured,low,mid,high,v,v*low,v*mid,v*high)))
    mu=v.sum()/measured.sum()
    obs,values=chans[0],chans[4]
    # Remove TRAIN drug and target main effects before transferring specificity.
    bd=torch.zeros(len(sd),device=device,dtype=obs.dtype)
    bt=torch.zeros(len(st),device=device,dtype=obs.dtype)
    for _ in range(8):
        bd=((values-(mu+bt)[None,:])*obs).sum(1)/(obs.sum(1)+5)
        bt=((values-(mu+bd)[:,None])*obs).sum(0)/(obs.sum(0)+5)
    effect_d=torch.where(ed.any(1),ed@bd,ld@bd)
    effect_t=torch.where(et.any(1),et@bt,lt@bt)
    baseline=mu+effect_d[q[0]]+effect_t[q[1]]
    resid=(values-mu-bd[:,None]-bt[None,:])*obs
    out=[descriptors[idx[0]],np.column_stack((ds[di],ts[ti],cs[di],ps[ti],
         baseline.cpu().numpy(),effect_d[q[0]].cpu().numpy(),effect_t[q[1]].cpu().numpy()))]
    for dw,tw in ((kd,et),(ed,kt),(kc,et),(ed,kp),(kd,kt),(kc,kp),
                  (kd,torch.ones_like(kt)/len(st)),(torch.ones_like(kd)/len(sd),kt)):
        z=((dw @ chans) @ tw.T)[:,q[0],q[1]].cpu().numpy()
        outfield=np.full((len(di),7),np.nan,dtype=np.float32)
        outfield[:,0]=z[0]
        for j,(num,den) in enumerate(((1,0),(3,0),(4,0),(5,1),(6,2),(7,3)),start=1):
            np.divide(z[num],z[den],out=outfield[:,j],where=z[den]>1e-12)
        out.append(outfield)
    for dw,tw in ((ld,lt),(lc,lp),(ed,lt),(ld,et),(ed,lp)):
        # Normalize by the mass of observed neighboring pairs, using absolute
        # weights only in the denominator so a missing pair cannot cause a pole.
        scale=(dw.abs()@obs@tw.abs().T)[q]
        value=(dw@resid@tw.T)[q]
        estimate=torch.where(scale>0,value/scale.clamp_min(.15),float("nan"))
        out.append(torch.stack((estimate,scale),dim=1).cpu().numpy())
    return np.column_stack(out).astype(np.float32),baseline.cpu().numpy()

def learn(data,y,mask,idx,dataset,mode,device):
    bounds=(5.,7.) if dataset=="davis" else tuple(np.quantile(y[mask],[1/3,.85]))
    if bounds[0]>=bounds[1]:raise ValueError("Non-distinct response strata")
    chem=chemical_descriptors(data["drugs"])
    xs,bs,ys=[],[],[]
    used=np.zeros_like(mask)
    for sup,rows in episodes(mask,mode):
        if used[rows].any():raise ValueError("Repeated training row")
        used[rows]=True
        x,offset=features(data,chem,y,sup,rows,bounds,device)
        xs.append(x);bs.append(offset);ys.append(y[rows])
    if not np.array_equal(used,mask):raise ValueError("Training coverage mismatch")
    x,offset,z=np.vstack(xs),np.concatenate(bs),np.concatenate(ys)
    del xs
    q,base=features(data,chem,y,mask,idx,bounds,device)
    groups=np.where(z<=bounds[0],0,np.where(z>=bounds[1],2,1))
    count=np.bincount(groups,minlength=3)
    if count.min()<32:raise ValueError("Insufficient group support")
    clf=HistGradientBoostingClassifier(**BOOST).fit(x,groups)
    proba=clf.predict_proba(q)
    strengths=[];heads={"classifier":clf}
    for k,name in enumerate(("lower","middle","upper")):
        keep=groups==k
        values,head=strength(x[keep],z[keep],q)
        strengths.append(values);heads[name]=head
    heads["residual"]=HistGradientBoostingRegressor(**BOOST).fit(x,z-offset)
    direct=(base+heads["residual"].predict(q)).clip(z.min(),z.max())
    expectation=(proba*np.column_stack(strengths)).sum(1)
    raw=dict(p_floor=proba[:,0],p_strong=proba[:,2],lower=strengths[0],middle=strengths[1],upper=strengths[2],
             continuous=.5*(expectation+direct),direct=direct,offset=base)
    return raw,dict(floor_threshold=float(bounds[0]),strong_threshold=float(bounds[1]),stratum_counts=count.tolist(),
                    fit_rows=len(z),input_columns=x.shape[1]),heads

def event_threshold(y,score):
    if np.unique(y).size<2:raise ValueError("Event calibration requires both labels")
    precision,recall,cuts=precision_recall_curve(y,score)
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(cuts[np.flatnonzero(np.isclose(f1,f1.max(),atol=1e-12,rtol=0))[-1]])

def decision(raw,previous,y_valid,keys_valid,dataset,mode,strong_threshold):
    y=np.asarray(y_valid)
    v=len(y)
    cal,confirm=partitions(keys_valid,mode)
    threshold=event_threshold(y[cal]>=strong_threshold,raw["p_strong"][:v][cal])
    special=dataset=="davis" and mode in ("cold_drug","cold_both")
    if special:
        # Only pairs with evidence specifically for the strong state move toward
        # its conditional strength. No uniform uplift of all non-floor scores.
        strong=(raw["p_strong"]>=threshold)&(raw["p_strong"]>raw["p_floor"]*.6)
        floor=(raw["p_floor"]>=.65)&(raw["p_strong"]<threshold)&~strong
        candidate=.5*previous+.5*raw["continuous"]
        candidate[strong]=raw["upper"][strong]
        candidate[floor]=.90*raw["lower"][floor]+.10*raw["continuous"][floor]
    else:
        candidate=raw["continuous"].copy()
    diff=candidate-previous
    # Balance targets rather than letting highly profiled kinases dominate the
    # selection of a model intended for a previously unmeasured protein.
    axis=1 if mode=="cold_target" else 0
    groups=np.array([k[axis] for k in keys_valid])
    def losses(mask,a):
        truth=y[mask];err=previous[:v][mask]+a*diff[:v][mask]-truth
        z=err**2
        _,inv=np.unique(groups[mask],return_inverse=True)
        macro=float((np.bincount(inv,weights=z)/np.bincount(inv)).mean())
        lo,hi=truth==5.,truth>=strong_threshold
        return dict(mse=float(z.mean()),mae=float(np.abs(err).mean()),macro_mse=macro,
                    floor_mse=float(z[lo].mean()) if special and lo.any() else None,
                    strong_mse=float(z[hi].mean()) if special and hi.any() else None)
    def obj(s,base):
        terms=("mse","floor_mse","strong_mse") if special else ("mse","macro_mse")
        if any(s[k] is None or base[k] is None for k in terms):
            return float("inf")
        return float(np.mean([s[k]/max(base[k],1e-8) for k in terms]))
    b=losses(cal,0.)
    options=[]
    for a in np.linspace(0,1,101):
        w=losses(cal,a)
        if (not special or mode!="cold_both" or w["floor_mse"]<=b["floor_mse"]) and w["mse"]<=1.02*b["mse"]:
            options.append((obj(w,b),float(a)))
    _,alpha=min(options)
    base=losses(confirm,0.);trial=losses(confirm,alpha)
    if special:
        good=(obj(trial,base)<1 and trial["mse"]<=1.02*base["mse"] and
              (mode!="cold_both" or trial["floor_mse"]<=base["floor_mse"]))
    else:
        good=(trial["mse"]<base["mse"] and trial["mae"]<base["mae"] and trial["macro_mse"]<=base["macro_mse"])
    accepted=bool(good and alpha>0)
    selected=alpha if accepted else 0.
    return dict(candidate=candidate,prediction=previous+selected*diff if accepted else previous.copy()),dict(
        alpha=selected,accepted=accepted,calibrated_alpha=alpha,event_cut=threshold,
        calibration_previous=b,calibration_proposed=losses(cal,alpha),confirmation_previous=base,
        confirmation_proposed=trial,calibration_n=int(cal.sum()),confirmation_n=int(confirm.sum()))
