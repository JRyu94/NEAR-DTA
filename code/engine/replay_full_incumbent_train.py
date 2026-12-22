import hashlib

import numpy as np

def internal_roles(mode, episode, di, ti, allowed, fold):
    # Deterministic index-driven split. No affinity value, from any role, is consulted.
    rng=np.random.RandomState(20261204+episode)
    support=np.flatnonzero(allowed[episode])
    held=np.flatnonzero(fold==episode)
    if mode=="warm":
        permitted=np.ones(len(support),bool)
        nd,nt=np.bincount(di[support]),np.bincount(ti[support])
        count=0
        for pos in rng.permutation(len(support)):
            if count>=round(len(support)*.15):break
            row=support[pos]
            if nd[di[row]]>1 and nt[ti[row]]>1:
                nd[di[row]]-=1
                nt[ti[row]]-=1
                permitted[pos]=False
                count+=1
        fit,val=support[permitted],support[~permitted]
    else:
        dv=np.zeros(len(support),bool);tv=np.zeros(len(support),bool)
        for active,index,flag in ((mode in ("cold_drug","cold_both"),di,dv),
                                  (mode in ("cold_target","cold_both"),ti,tv)):
            if active:
                ids=np.unique(index[support])
                take=min(max(8,round(.2*len(ids))),len(ids)-2)
                flag[:]=np.isin(index[support],rng.permutation(ids)[:take])
        fit=support[~(dv|tv)]
        val=support[(dv&tv) if mode=="cold_both" else (dv|tv)]
    def exposed(rows):
        return ((np.isin(di[rows],di[fit])==(mode in ("warm","cold_target")))
                & (np.isin(ti[rows],ti[fit])==(mode in ("warm","cold_drug"))))
    # Archive uncovered original rows explicitly. A cold-drug/cold-both pair cannot stand in for a warm pair.
    valid_rows=val[exposed(val)]
    keep=exposed(held)
    if len(np.intersect1d(fit,valid_rows)) or len(np.intersect1d(support,held)):
        raise ValueError("Train/holdout overlap")
    return fit,valid_rows,held[keep],held[~keep]

def role_audit(train, ids):
    fit,valid,held,dropped=ids
    record={"train":fit,"inner_valid":valid,"held":held,"exposure_incompatible":dropped}
    keys={k:hashlib.sha256(np.asarray(v,dtype="<i8").tobytes()).hexdigest() for k,v in record.items()}
    pseudo=dict(train=[train[i] for i in fit],valid=[train[i] for i in valid],test=[train[i][:2] for i in held])
    return pseudo,dict(rows={k:len(v) for k,v in record.items()},id_sha256=keys)
