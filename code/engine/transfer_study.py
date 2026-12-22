import hashlib

import numpy as np

from scipy.optimize import minimize

import cold_profile_kernel as old_kernel

import transfer_target_kernel as transfer

PUBLIC = tuple(f"fold_{i}" for i in range(1,6))

def hashgroup(text):
    return int.from_bytes(hashlib.sha256(("inductive-panel-v1|"+text).encode()).digest()[:4],"big")%5

def inner_split(y, drugs, targets, kind):
    obs=np.isfinite(y)
    rows, cols=np.nonzero(obs)
    dg=np.array([hashgroup(d)==0 for d in drugs])
    tg=np.array([hashgroup(t)==0 for t in targets])
    if kind=="warm":
        held=np.zeros_like(obs)
        held[rows,cols]=[hashgroup(drugs[i]+"|"+targets[j])==0 for i,j in zip(rows,cols)]
        mask=obs & ~held
    elif kind=="cold_drug":
        held=obs & dg[:,None]
        mask=obs & ~dg[:,None]
    elif kind=="cold_target":
        held=obs & tg[None,:]
        mask=obs & ~tg[None,:]
    else:
        held=obs & dg[:,None] & tg[None,:]
        mask=obs & ~dg[:,None] & ~tg[None,:]
    r,c=np.nonzero(held)
    use=(mask.any(1)[r]==(kind in ("warm","cold_target"))) & (mask.any(0)[c]==(kind in ("warm","cold_drug")))
    if not use.any() or mask[r[use],c[use]].any():
        raise ValueError("Invalid inner roles")
    return mask,(r[use],c[use])

def learners(kd, kt, y, mask, idx, kind):
    import transfer_latent
    values=transfer.fit_predict(kd,kt,y,mask,idx,"cpu")
    pk=(kt["pocket"]+kt["domain"])*.5
    values["latent"]=transfer_latent.fit_predict(kd,pk,y,mask,idx,"cpu")
    pred=old_kernel.fit_predict(kd,y,mask,"cpu")["profile"]
    seen=np.flatnonzero(mask.any(0))
    panel=np.where(mask,y,pred)
    qd,qt=idx
    neighbor=np.empty(len(qd))
    for t in np.unique(qt):
        eligible=seen[seen!=t]
        sims=pk[t,eligible]
        order=np.argsort(-sims,kind="stable")[:8]
        weight=np.exp((sims[order]-sims[order[0]])/.055)
        i=qt==t
        neighbor[i]=panel[np.ix_(qd[i],eligible[order])]@(weight/weight.sum())
    values["neighbor"]=neighbor
    if kind in ("warm","cold_drug"):
        values["chemical"]=pred[idx]
    if not all(np.isfinite(v).all() for v in values.values()):
        raise RuntimeError("Undefined component prediction")
    return values

def blend(values, y):
    matrix=np.column_stack(list(values.values()))
    e=matrix-y[:,None]
    n=matrix.shape[1]
    gram=e.T@e/len(y)+.001*np.eye(n)
    w0=np.full(n,1./n)
    result=minimize(lambda w:float(w@gram@w), w0, jac=lambda w:2*gram@w,
                    bounds=[(0.,1.)]*n,constraints=[dict(type="eq",fun=lambda w:w.sum()-1)],
                    method="SLSQP",options=dict(ftol=1e-12,maxiter=300))
    if not result.success: raise RuntimeError(result.message)
    w=np.maximum(0.,result.x)
    return w/w.sum()
