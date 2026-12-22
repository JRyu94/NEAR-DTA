"""Single-arm NEAR-DTA developer driver. Supply prepared inputs. No test responses allowed."""
import argparse
import hashlib
import os
from pathlib import Path
import random
import sys

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parent / 'engine'))

import numpy as np
import torch
import binding_regimes
import cold_profile_neural
import conditional_residual_readout
import external_panel_fit as ep
import fit_joint_kernel_completion
import kiba_native
import late
from near_dta import neighborhood as nb
from near_dta.masking import SETTINGS, policies
import panel_neighbors
import residual_panel
import run_residual_readout
import tail_specificity
import transfer_latent
from threadpoolctl import threadpool_limits

DRUG_FIELDS = ('kd', 'circular', 'pharmacophore', 'topology', 'extra_ligand')
TARGET_FIELDS = ('domain', 'pocket', 'geometry', 'extra_target')


def read(path, expected):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(expected):
            raise ValueError(f'{path.name} unexpected/missing arrays {set(expected)^set(f.files)}')
        return dict(f)


def check_vector(a, kind, n=None):
    if a.dtype.kind not in kind or a.ndim != 1 or not len(a) or (n is not None and len(a)!=n):
        raise ValueError('Invalid vector length or type')
    if kind != 'U' and not np.isfinite(a).all():
        raise ValueError('Nonfinite vector')
    return a


def load(path, dataset, mode):
    fields = DRUG_FIELDS + TARGET_FIELDS + ('drugs','targets','sequences')
    d = read(path/'features.npz', fields)
    for name in ('drugs','targets','sequences'):
        d[name] = check_vector(d[name], 'U').tolist()
        if not all(d[name]) or (name != 'sequences' and len(set(d[name])) != len(d[name])):
            raise ValueError(name)
    if len(d['sequences']) != len(d['targets']):
        raise ValueError('Sequence alignment')
    for field in DRUG_FIELDS + TARGET_FIELDS:
        n = len(d['drugs' if field in DRUG_FIELDS else 'targets'])
        a = d[field]
        if a.shape != (n,n) or a.dtype.kind != 'f' or not np.isfinite(a).all():
            raise ValueError(field)
    z = read(path/'roles.npz','train_d train_t train_y valid_d valid_t valid_y test_d test_t'.split())
    split = {}
    for role in ('train','valid','test'):
        i = check_vector(z[role+'_d'],'iu')
        j = check_vector(z[role+'_t'],'iu',len(i))
        if i.min()<0 or j.min()<0 or i.max()>=len(d['drugs']) or j.max()>=len(d['targets']):
            raise ValueError('Axis index outside the roster')
        keys = [(d['drugs'][a],d['targets'][b]) for a,b in zip(i,j)]
        split[role] = keys if role=='test' else [
            k+(float(v),) for k,v in zip(keys,check_vector(z[role+'_y'],'f',len(i)))]
    ep.data_roles(d,split,mode)
    for axis,cold in enumerate(('cold_drug','cold_target')):
        if mode in (cold,'cold_both') and {k[axis] for k in split['valid']} & {k[axis] for k in split['test']}:
            raise ValueError('Cold entity shared by validation and test')
    legacy = None
    if dataset=='kiba':
        chemical = ('gram','bits','morgan') if mode in kiba_native._CHEM else ()
        f = path/'kiba.npz'
        old = read(f, ('valid','test','valid_d','valid_t','test_d','test_t') + chemical)
        legacy = dict(mode=mode,checkpoint=hashlib.sha256(f.read_bytes()).hexdigest(),
                      split_sha256=hashlib.sha256((path/'roles.npz').read_bytes()).hexdigest())
        for r in ('valid','test'):
            for k in ('_d','_t'):
                np.testing.assert_array_equal(old[r+k],z[r+k])
            legacy[r] = check_vector(old[r],'f',len(split[r])).astype(float)
        if chemical:
            legacy['chem'] = {k:old[k] for k in chemical}
            n = len(d['drugs'])
            for k in chemical:
                arr = old[k]
                if (arr.ndim!=2 or arr.shape[0]!=n or (k!='bits' and arr.shape[1]!=n)
                        or not np.isfinite(arr).all()):
                    raise ValueError(k)
    return d,split,legacy,z


def configure(seed,arm,dataset,*,pair_features=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    late.POLICY = dataset
    for mod in (cold_profile_neural,transfer_latent,residual_panel):
        mod.CONFIG['seed'] = seed
    conditional_residual_readout.DESIGN['seed'] = 411204 + (seed - nb.SEEDS[0])*17
    binding_regimes.BOOST['random_state'] = seed
    tail_specificity.DESIGN['seed'] = seed
    original = tail_specificity.decision
    def safe(raw,p,y,keys,d,m,threshold):
        try:
            return original(raw,p,y,keys,d,m,threshold)
        except ValueError as e:
            if d!='davis' or str(e)!='Event calibration requires both labels':
                raise
            return {'prediction':p.copy()},{'accepted':False,'reason':str(e)}
    tail_specificity.decision = safe
    def component(*args):
        if arm=='intact':
            return nb.fit_predict(*args,seed=seed,pair_control=pair_features)
        return nb.fit_variants(*args,seed=seed)[arm]
    panel_neighbors.fit_predict = component


def fit(desc,split,legacy,dataset,mode,*,pair_errors=False):
    oof = None
    records = []
    def first(d,s,m,device,*,internal_pair_control=False):
        nonlocal oof
        y,mask,q,v,_,t = ep.data_roles(d,s,m,internal_pair_control=internal_pair_control)
        if dataset=='kiba':
            B,direct,oof,weights = kiba_native.native_compute(
                ep,d,s,m,device,ep.panel.base_predictions,legacy,pair_control=pair_errors)
        else:
            kt = {k:d[k] for k in ('domain','pocket')}
            vals = ep.panel.base_predictions(d['kd'],kt,y,mask,q,m)
            cal,_ = ep.partitions(v,m)
            weights = ep.panel.weights({k:a[:len(v)][cal] for k,a in vals.items()},t[cal])
            B = np.column_stack(list(vals.values())) @ weights
            direct = ep.structure.fit_predict({k:d[k] for k in ep.direct.CHEMISTRY},
                                              dict(kt,geometry=d['geometry']),y,mask,q,device)
        rule,_,_ = ep.direct.select(t,B[:len(v)],direct[:len(v)],v,m)
        B,direct = B.astype(float),direct.astype(float)
        records.append(B[len(v):])
        return B + rule['alpha']*(direct-B) if rule['accepted'] else B
    outer = ep.data_roles(desc,split,mode)
    y,mask,query,valid,test,truth = outer
    base = first(desc,split,mode,'cpu')
    prev,_ = late._to_joint(desc,outer,mode,base,'cpu')
    if dataset=='kiba':
        idx = np.column_stack(np.nonzero(np.isfinite(oof)))
        anchor = oof[tuple(idx.T)]
    else:
        desc['v0_refit'] = first
        idx,anchor,_ = late._oof(desc,split['train'],mask,mode,'cpu',pair_control=pair_errors)
    if not len(idx) or not mask[tuple(idx.T)].all():
        raise ValueError('Invalid refit targets')
    chem = fit_joint_kernel_completion.chemical_kernel(desc)
    raw = conditional_residual_readout.predict_corrections(
        idx,y[tuple(idx.T)],anchor,np.column_stack(query),prev,chem,desc['pocket'])
    sel,decision = run_residual_readout.choose_train(prev,raw,truth,valid,mode)
    return dict(prediction=late._vector(sel['selected'],len(test)),B=records[0],Z=base[len(valid):],
                before_final=prev[len(valid):],residual_choice=decision['chosen'],n_refit=len(idx))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=('davis','kiba','metz'))
    p.add_argument('mode',choices=nb.MODES)
    p.add_argument('input',type=Path)
    p.add_argument('--arm',choices=nb.ARMS,default='intact')
    p.add_argument('--masking',choices=SETTINGS,default='both',
                   help='Stages matching the exposure. Pair is the size-matched control.')
    p.add_argument('--seed',choices=nb.SEEDS,default=nb.SEEDS[0],type=int)
    p.add_argument('--output',type=Path,help='If omitted only validate the inputs.')
    args = p.parse_args()
    pf, pe = policies(args.mode, args.arm, args.masking)
    d,s,legacy,z = load(args.input,args.dataset,args.mode)
    print({k:len(v) for k,v in s.items()},flush=True)
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        configure(args.seed,args.arm,args.dataset,pair_features=pf)
        with threadpool_limits(limits=1):
            out = fit(d,s,legacy,args.dataset,args.mode,pair_errors=pe)
        with args.output.open('xb') as f:
            np.savez_compressed(f,**out,test_d=z['test_d'],test_t=z['test_t'],
                                seed=args.seed,arm=args.arm,dataset=args.dataset,mode=args.mode,
                                masking=args.masking)


if __name__=='__main__':
    main()
