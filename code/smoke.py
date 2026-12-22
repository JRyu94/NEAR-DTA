"""Generate a synthetic, uninformative warm panel and exercise the full CPU fitting path once."""
import tempfile
from pathlib import Path
import numpy as np
import fit_prepared as f

def main():
    rng=np.random.default_rng(123)
    n=40
    drugs=np.array(['C'*(i//4+1)+('O','N','Br','F')[i%4] for i in range(n)])
    targets=np.array(['test%02d'%i for i in range(n)])
    seq=np.array([''.join(rng.choice(list('ACDEFGHIKLMNPQRSTVWY'),80)) for _ in targets])
    def kernel():
        x=rng.normal(size=(n,15))
        x=x/np.linalg.norm(x,axis=1,keepdims=True)
        return .5+.5*x@x.T
    with tempfile.TemporaryDirectory() as td:
        td=Path(td)
        np.savez(td/'features.npz',drugs=drugs,targets=targets,sequences=seq,
                 **{k:kernel() for k in f.DRUG_FIELDS+f.TARGET_FIELDS})
        z={}
        for r,indices in zip(('train','valid','test'),np.split(rng.permutation(n*n),[1120,1350])):
            z[r+'_d'],z[r+'_t']=np.divmod(indices,n)
            if r!='test':
                z[r+'_y']=rng.normal(6.,1.,len(indices))
        np.savez(td/'roles.npz',**z)
        d,s,l,_=f.load(td,'metz','warm')
        f.configure(20261204,'intact','metz')
        with f.threadpool_limits(limits=1):
            a=f.fit(d,s,l,'metz','warm')
        assert np.isfinite(a['prediction']).all() and a['prediction'].shape==(250,)
        assert 0<a['n_refit']<=1120
        print('Synthetic fit passed. Test outputs:',len(a['prediction']),'refit labels:',a['n_refit'])

if __name__=='__main__':
    main()

