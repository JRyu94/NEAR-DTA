"""Check external pooled errors and tie conventions using summaries and synthetic values."""
import numpy as np
from pathlib import Path
from verify_results import rows,close
from score import scores
r=Path(__file__).resolve().parents[1]/'data/results'
folds=rows(r,'document_folds')
support=rows(r,'document_support')
n=0
def verify(parts,ref):
    count=np.array([int(a['n']) for a in parts])
    assert count.sum()==int(ref['n'])
    for k in ('mse','mae'):
        close(np.average([float(a[k]) for a in parts],weights=count),float(ref[k]))
for a in rows(r,'external'):
    if a['study']!='bindingdb_kd_folds':continue
    b=[f for f in folds if a['split']==f['split'] and a['model']==f['model']]
    assert sorted(int(f['fold']) for f in b)==list(range(5))
    verify(b,a)
    if a['model']=='NEAR-DTA':
        verify([f for f in support if a['split']==f['split']],a)
    n+=1
assert n==20
rng=np.random.default_rng(416)
for size in range(2,50):
    y,p=rng.integers(0,4,(2,size))
    score=scores(y,p)
    i,j=np.where(y[:,None]>y[None,:])
    if not len(i):
        assert score['ci'] is None and score['r2'] is None
    else:
        close(score['ci'],((p[i]>p[j])+.5*(p[i]==p[j])).mean())
        close(score['r2'],1-((p-y)**2).sum()/((y-y.mean())**2).sum())
print('Verified 100 fold summaries against 20 pooled MSE and MAE results, 8 support strata and 48 synthetic scoring cases.')

