"""Score an ordered TEST vector with separate keyed labels. Never called by fitting."""
import argparse
import json
from pathlib import Path
import numpy as np


def scores(y,p):
    y,p=np.asarray(y,dtype=float),np.asarray(p,dtype=float)
    if y.shape!=p.shape or y.ndim!=1 or not len(y) or not np.isfinite([y,p]).all():
        raise ValueError('Need finite, nonempty, one-dimensional arrays of equal lengths')
    order=np.argsort(y,kind='stable')
    sorted_y=y[order]
    _,r=np.unique(p[order],return_inverse=True)
    bins=[0]*(len(y)+1)
    def count(i):
        total=0
        while i:
            total+=bins[i]
            i-=i&-i
        return total
    pairs=concordant2=begin=0
    for end in np.r_[np.flatnonzero(np.diff(sorted_y))+1,len(y)].tolist():
        pairs+=begin*(end-begin)
        for j in r[begin:end].tolist():
            concordant2+=count(j)+count(j+1)
        for j in r[begin:end].tolist():
            i=j+1
            while i<=len(y):
                bins[i]+=1
                i+=i&-i
        begin=end
    mse=float(np.mean((p-y)**2))
    return dict(n=len(y),mse=mse,mae=float(np.mean(np.abs(p-y))),
                ci=concordant2/(2*pairs) if pairs else None,
                r2=1-mse/float(np.var(y)) if pairs else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions',type=Path)
    p.add_argument('labels',type=Path)
    p.add_argument('--key',default='prediction')
    args=p.parse_args()
    with np.load(args.predictions,allow_pickle=False) as a,np.load(args.labels,allow_pickle=False) as b:
        for key in ('test_d','test_t'):
            np.testing.assert_array_equal(a[key],b[key])
            if a[key].shape!=a[args.key].shape:
                raise ValueError('Index shape mismatch')
        if len(set(zip(a['test_d'],a['test_t'])))!=len(a['test_d']):
            raise ValueError('Repeated test cells')
        print(json.dumps(scores(b['test_y'],a[args.key]),allow_nan=False))


if __name__=='__main__':
    main()

