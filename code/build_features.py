"""Convert privately sourced, aligned panel inputs to kernels. See PREPARED.md."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'engine'))
import external_panel_features as env
from specificity_features import context_features,ligand_view
from transfer_target_features import ANCHORS
from cold_profile_study import fingerprints

def protein_features(sequences,cores,coords,embeddings,*,kiba=False):
    """All maps include three extra anchor keys. Caller verifies construct and alignment."""
    keys=['anchor:'+a for a in ANCHORS]
    targets=[k for k in sequences if k not in keys]
    if not set(keys).issubset(sequences) or any(set(m)!=set(sequences) for m in (cores,coords,embeddings)):
        raise ValueError('Input maps must cover all study proteins and anchors')
    features=env.target_features(sequences,cores,coords,embeddings,kiba=kiba)
    seq=[sequences[k] for k in targets]
    features['extra_target']=context_features(seq,features['pocket'],
        {a:sequences[k] for a,k in zip(ANCHORS,keys)},
        {a:cores[k] for a,k in zip(ANCHORS,keys)})[0].astype(np.float32)
    return features


def build(drugs,sequences,cores,coords,embeddings,*,kiba=False):
    """Single-environment API. See REPRODUCE.md for the split RDKit environments."""
    features=env.ligand_features(drugs)
    features['extra_ligand']=ligand_view(drugs)[0].astype(np.float32)
    features.update(protein_features(sequences,cores,coords,embeddings,kiba=kiba))
    targets=[k for k in sequences if k not in {'anchor:'+a for a in ANCHORS}]
    seq=[sequences[k] for k in targets]
    return dict(drugs=np.asarray(drugs),targets=np.asarray(targets),sequences=np.asarray(seq),**features)

if __name__=='__main__':
    rng=np.random.default_rng(644)
    keys=['t1','t2']+['anchor:'+a for a in ANCHORS]
    seq={k:'ACDEFGHIKLMNPQRSTVWY' for k in keys}
    emb={k:rng.normal(size=(20,1280)).astype('f') for k in keys}
    core={k:np.arange(4,10) if k!='t2' else None for k in keys}
    desc={k:np.eye(4)[i%4] if k!='t2' else None for i,k in enumerate(keys)}
    drugs=['CCN','CCO','CCC']
    result=build(drugs,seq,core,desc,emb)
    assert fingerprints(drugs)['bits'].shape==(3,4096)
    for key,a in result.items():
        if a.ndim==2:
            assert np.isfinite(a).all()
            np.testing.assert_allclose(a,a.T,atol=1e-6)
    print('Synthetic feature construction passed.')

