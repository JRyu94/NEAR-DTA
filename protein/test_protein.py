"""Deterministic CPU checks using synthetic data only."""
import tempfile
from pathlib import Path
import numpy as np
import protein_kernels as pk

def test():
    rng=np.random.default_rng(123)
    seq=pk.AA*4
    idx=np.arange(5,23)
    region=np.repeat([0,1,2],6)
    conf=rng.uniform(.6,1,len(idx))
    with tempfile.TemporaryDirectory() as td:
        paths={}
        for key in (*pk.ANCHORS,"proxy"):
            path=Path(td)/(key+".npz")
            paths[key]=path
            xyz=rng.normal(0,4,(len(idx),3))
            tokens=rng.standard_normal((len(seq),1280),dtype=np.float32)
            pocket={} if key=="proxy" else dict(index=idx,region=region,ca=xyz,confidence=conf)
            np.savez(path,sequence=seq,tokens=tokens,**pocket)
        refs={k:paths[k] for k in pk.ANCHORS}
        out=pk.build(paths,refs)
        assert out["observed_geometry"].tolist()==[True,True,True,False]
        for name in ("domain","pocket","geometry"):
            x=out[name]
            np.testing.assert_allclose(x,x.T,atol=1e-12)
            np.testing.assert_allclose(np.diag(x),1.)
            assert np.linalg.eigvalsh(x).min()>-1e-9
        a=pk.histogram(seq,idx,xyz,region,conf)
        b=pk.histogram(seq,idx[::-1],xyz[::-1][:,[1,2,0]]+34,region[::-1],conf[::-1])
        np.testing.assert_allclose(a,b,atol=1e-12)
        toks=pk.embed("A"*1200,lambda s:np.full((len(s),1280),len(s),dtype=np.float32))
        np.testing.assert_array_equal(toks[[871,872,999,1000],0],[1000,664,664,328])

if __name__=="__main__":
    test()
    print("PASS synthetic protein kernel checks")
