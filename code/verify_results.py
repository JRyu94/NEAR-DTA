"""Validate the NEAR-DTA aggregate deposit. No network or fitting is required."""
import argparse
import csv
import hashlib
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

KEYS = [(panel, mode) for panel in ('davis','kiba','metz')
        for mode in ('warm','cold_drug','cold_target','cold_both')]
ARMS = ('drug','target','joint','pocket','mean')
GROUPS = ('connectivity','scaffold','sequence')
METRICS = ('mse','mae','ci','r2')
DRAWS = 100000


def check(condition, label):
    if not condition:
        raise ValueError(label)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-9)


def rows(root, name):
    with (root / (name+'.csv')).open(encoding='utf8',newline='') as file:
        return list(csv.DictReader(file))


def values(row, prefix=''):
    return np.array([float(row[prefix+k]) for k in METRICS])


def on_panel(row, key):
    return (row['dataset'],row['split']) == key


def ranks(root):
    table = rows(root,'comparisons')
    check(len(table)==192,'Comparison inventory size')
    recovered = {(r['dataset'],r['split'],r['model']) for r in table if r['inventory']=='recovered'}
    check(recovered=={(p,s,'KANPM-DTA') for p,s in KEYS if p!='davis'},'Recovered comparisons')
    check(sum(r['inventory']=='primary' for r in table)==176 and
          sum(r['inventory']=='later' for r in table)==8,'Comparison groups')
    for label in ('primary','expanded'):
        wins, gain = [], []
        for key in KEYS:
            sub = [r for r in table if on_panel(r,key) and
                   (r['inventory']=='primary' or label=='expanded')]
            check(len({r['model'] for r in sub})==len(sub) and len({r['n'] for r in sub})==1,
                  'Duplicate model or unequal n')
            our, = [values(r) for r in sub if r['model']=='NEAR-DTA']
            competitors = np.stack([values(r) for r in sub if r['model']!='NEAR-DTA'])
            sign = np.array([1,1,-1,-1])
            best = (sign*competitors).min(0)
            wins.append(sign*our < best)
            gain.append(100*(1-our[0]/best[0]))
        print(label, 'first places (MSE, MAE, CI, R2)', np.sum(wins,0).tolist(),
              'mean relative MSE reduction %.5f%%' % np.mean(gain))
        check(np.array_equal(np.sum(wins,0), [10,8,9,10]), label+' ranking')
        check(int(np.all(wins,axis=1).sum())==8, label+' joint ranking')
    ext = rows(root,'external')
    doc = [r for r in ext if r['study']=='bindingdb_kd_folds' and r['model']=='NEAR-DTA']
    check(sum(int(r['n']) for r in doc)==19947,'Document split')
    print('Document folds:', [int(r['n']) for r in doc])
    for ds in sorted({r['study'] for r in ext}):
        for mode in sorted({r['split'] for r in ext}):
            group = [r for r in ext if r['study']==ds and r['split']==mode]
            check(len({r['n'] for r in group})==1,'External denominators')
            if group[0]['n']=='0':
                check(ds=='davis_to_bindingdb_kd' and mode=='warm' and len(group)==1
                      and group[0]['mse']=='','Ineligible cell')
                continue
            focal, = [r for r in group if r['model']=='NEAR-DTA']
            if ds!='bindingdb_kd_folds':
                check(float(focal['mse']) > min(float(r['mse']) for r in group),
                      'Transfer comparison')


def selection(scope):
    if scope=='all':
        return list(range(12))
    if scope=='cold':
        return [i for i,(_,s) in enumerate(KEYS) if s!='warm']
    return [i for i,k in enumerate(KEYS) if scope in k or scope=='/'.join(k)]


def bootstrap(bank, group, sensitivity):
    """Resample the union of groups. Multiplicities are shared across all settings."""
    n = len(bank)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261217,GROUPS.index(group)])))
    output = np.empty((DRAWS,2,2) if sensitivity else (DRAWS,12,5,2))
    for start in range(0,DRAWS,128):
        stop = min(start+128,DRAWS)
        mult = rng.multinomial(n,np.full(n,1./n),size=stop-start)
        sums = (mult@bank.reshape(n,-1)).reshape(stop-start,*bank.shape[1:])
        ref = sums[:,:,:2 if sensitivity else 1]
        alt = sums[:,:,2:] if sensitivity else sums[:,:,1:]
        rel = np.divide(100*(alt-ref),ref,out=np.full_like(alt-ref,np.nan),where=ref>0)
        output[start:stop] = rel.mean(1) if sensitivity else rel
    return output


def verify_intervals(bank, reference, group, sensitivity):
    sampling = bootstrap(bank,group,sensitivity)
    for r in reference:
        j = METRICS.index(r['metric'])
        if sensitivity:
            series = sampling[:,('tree','mean').index(r['comparator']),j]
            family = 4
        else:
            ix = selection(r['scope'])
            family = 120 if len(ix)==1 else 10
            check(family==int(r['family_size']) and len(ix)==int(r['settings']), 'Scope')
            series = sampling[:,ix,ARMS.index(r['arm']),j].mean(1)
        series = series[np.isfinite(series)]
        check(len(series)==int(r['draws' if sensitivity else 'valid_draws']), 'Number of valid draws')
        q = .025/family
        close(np.quantile(series,[.025,.975,q,1-q],method='linear'),
              [float(r[x]) for x in ('lo95','hi95','lo_adj','hi_adj')])
    print(group, len(reference), 'paired intervals verified', flush=True)


def evaluate(root, tag, intervals):
    sensitivity = tag=='sensitivity'
    arms = ('tree','mean','rule') if sensitivity else ARMS
    scores = rows(root,tag+'_settings')
    seeds = rows(root,tag+'_seeds')
    refs = rows(root,tag+'_intervals')
    points, n = [], []
    for key in KEYS:
        stack = []
        for arm in arms:
            setting, = [r for r in scores if on_panel(r,key) and r['arm']==arm]
            runs = [r for r in seeds if on_panel(r,key) and r['arm']==arm]
            check(sorted(int(r['seed']) for r in runs)==[20261204,20261205,20261206], 'Seed set')
            close(np.mean([values(r) for r in runs],0),values(setting))
            if not sensitivity:
                close(np.mean([values(r,'final_') for r in runs],0),values(setting,'final_'))
                if not stack:
                    stack.append(values(setting,'final_'))
                    focal, = [r for r in rows(root,'comparisons') if on_panel(r,key) and r['model']=='NEAR-DTA']
                    close(stack[0],values(focal))
            stack.append(values(setting))
        points.append(stack)
        n.append(int(setting['n']))
    check(sum(n)==(120944 if sensitivity else 117395),'Exposure count')
    x = np.array(points)
    cold = selection('cold')
    mean = x[:,1 if sensitivity else -1,0]
    delta = 100*(mean/x[:,0,0]-1)
    if sensitivity:
        close(x[:,2],np.where((np.arange(12)%4==0)[:,None],x[:,0],x[:,1]))
    print(tag, 'cold MSE wins for Mean', int(np.sum(delta[cold]<0)),
          'of 9. Mean change %.4f%%' % delta[cold].mean(), flush=True)
    total = 0
    with np.load(root/(tag+'_loss_sums.npz'),allow_pickle=False) as sums:
        check(set(sums.files)==set(GROUPS), 'Grouping keys')
        for group in GROUPS:
            bank = sums[group]
            check(np.all(np.isfinite(bank)) and bank.min()>=0,'Loss totals')
            close(bank.sum(0)/np.array(n)[:,None,None],x[:,:,:2])
            if intervals:
                selected = [r for r in refs if r['grouping']==group]
                verify_intervals(bank,selected,group,sensitivity)
                total += len(selected)
    if intervals:
        check(total==(12 if sensitivity else 630),'Interval count')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path, help='Extracted data directory with inputs/, results/ and SHA256SUMS')
    p.add_argument('--intervals', action='store_true', help='Use 100000 paired draws per grouping and assignment')
    opt = p.parse_args()
    root = opt.data.resolve()
    for line in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        h,name = line.split('  ',1)
        path = (root/name).resolve()
        path.relative_to(root)
        check(hashlib.sha256(path.read_bytes()).hexdigest()==h, name)
    ranks(root/'results')
    for tag in ('primary','sensitivity'):
        evaluate(root/'results',tag,opt.intervals)
    print('Completed. All calculations use stored aggregate statistics.')


if __name__=='__main__':
    main()
