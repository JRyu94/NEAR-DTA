"""Compute the NEAR-DTA domain, aligned pocket and pocket geometry kernels.

Array inputs only. No affinities, model downloads, or model selection.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

ANCHORS = ("P00519", "P24941", "P31749")
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_ID = {a:i for i,a in enumerate(AA)}
TYPES = ("AVILM", "FYW", "STNQ", "KRH", "DE", "C", "GP", "X")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def gram(x):
    z = unit(np.asarray(x, dtype=np.float64))
    return z @ z.T


def normalize(k):
    n = np.sqrt(k.diagonal())
    if not np.isfinite(k).all() or n.min() < 1e-6:
        raise ValueError("Degenerate or nonfinite kernel")
    return (k + k.T) * 0.5 / np.outer(n,n)


def embed(sequence, infer):
    """infer(piece) returns final-layer residue features without special tokens."""
    n = len(sequence)
    a = np.zeros((n,1280), dtype=np.float32)
    count = np.zeros((n,1), dtype=np.float32)
    for start in range(0,n,872):
        piece = sequence[start:start+1000]
        x = np.asarray(infer(piece), dtype=np.float32)
        if x.shape != (len(piece),1280) or not np.isfinite(x).all():
            raise ValueError("Window embeddings do not match the sequence")
        a[start:start+len(piece)] += x
        count[start:start+len(piece)] += 1
        if start+len(piece)==n:
            break
    return a/count


def histogram(sequence, index, ca, region, confidence):
    """Typed C-alpha radial histogram, with the same bins as the training inputs."""
    idx = np.asarray(index,dtype=int)
    ca = np.asarray(ca,dtype=float)
    confidence = np.asarray(confidence,dtype=float)
    region = np.asarray(region,dtype=int)
    n = len(idx)
    if (n < 2 or len(set(idx)) != n or idx.min()<0 or idx.max()>=len(sequence)
        or ca.shape!=(n,3) or not np.isfinite(ca).all() or region.shape!=(n,)
        or not np.isin(region,[0,1,2]).all() or not (region==0).any()
        or confidence.shape!=(n,) or not np.isfinite(confidence).all()
        or (confidence<0).any() or (confidence>1).any()):
        raise ValueError("Invalid pocket coordinates, residue indices, regions or confidence")
    group = {a:i for i,aa in enumerate(TYPES) for a in aa}
    ids = np.array([group.get(sequence[k],7) for k in idx])
    i,j = np.triu_indices(n,1)
    keep = (region[i]==0)|(region[j]==0)|((region[i]==1)&(region[j]==1))
    i,j = i[keep],j[keep]
    dist = np.linalg.norm(ca[i]-ca[j],axis=1)
    bins = np.exp(-0.5*((dist[:,None]-np.arange(2.,31.,2.))/1.5)**2)
    bins *= (confidence[i]*confidence[j])[:,None]
    region_pair = 3*np.minimum(region[i],region[j])+np.maximum(region[i],region[j])
    type_pair = 8*np.minimum(ids[i],ids[j])+np.maximum(ids[i],ids[j])
    h = np.zeros((9*64,15))
    np.add.at(h,64*region_pair+type_pair,bins)
    if not h.any():
        raise ValueError("No eligible distances")
    return unit(np.sqrt(h.ravel()))


def window(core,n):
    if core is None:
        return 0,n
    lo,hi = np.quantile(core,[.05,.95])
    return max(0,int(lo)-55),min(n,int(np.ceil(hi))+111)


def read_record(path):
    with np.load(path,allow_pickle=False) as x:
        seq = str(x["sequence"].item())
        tokens = x["tokens"].astype(np.float32)
        if not seq or tokens.shape!=(len(seq),1280) or not np.isfinite(tokens).all():
            raise ValueError("Invalid ESM residue matrix")
        if "descriptor" in x and "ca" not in x:
            core = np.sort(x["core"].astype(int))
            z = x["descriptor"].astype(float)
            if (z.shape!=(8640,) or not np.isfinite(z).all()
                or not np.isclose(np.linalg.norm(z),1.) or (z<0).any()):
                raise ValueError("Expected a nonnegative unit vector of length 8640")
        elif "ca" in x:
            z = histogram(seq,x["index"],x["ca"],x["region"],x["confidence"])
            core = np.sort(x["index"][x["region"]==0].astype(int))
        else:
            if set(x.files)&{"index","region","confidence","core"}:
                raise ValueError("Incomplete pocket record")
            return seq,tokens,None,None
        if not core.size or len(set(core))!=len(core) or core.min()<0 or core.max()>=len(seq):
            raise ValueError("Invalid core positions")
        return seq,tokens,core,z


def alignment_features(target,refs,aa,aligner):
    seq,tokens,core,_ = target
    lo,hi = window(core,len(seq))
    local = "".join(a if a in aligner.substitution_matrix.alphabet else "X" for a in seq[lo:hi])
    ids = np.array([AA_ID.get(a,20) for a in seq])
    centered = unit(tokens-tokens.mean(0))
    domain,site,context = [],[],[]
    for ref,pos in refs:
        amap = np.full(len(ref),-1,dtype=int)
        best = next(iter(aligner.align(ref,local)),None)
        if best is not None:
            for (a,b),(c,d) in zip(*best.aligned):
                amap[a:b]=np.arange(c+lo,d+lo)
        codes = np.full(len(ref),20,dtype=int)
        codes[amap>=0]=ids[amap[amap>=0]]
        domain.append((aa[codes]/np.sqrt(len(ref))).ravel())
        site.append((aa[codes[pos]]/np.sqrt(len(pos))).ravel())
        idx=amap[pos]
        emb = np.zeros((len(idx),1280),dtype=np.float32)
        emb[idx>=0]=centered[idx[idx>=0]]
        context.append((emb/np.sqrt(len(idx))).astype(np.float32).ravel())
    a,b,c = ids[:-2],ids[1:-1],ids[2:]
    ok=(a<20)&(b<20)&(c<20)
    counts = np.sqrt(np.bincount((400*a+20*b+c)[ok],minlength=8000))
    return np.concatenate(domain),np.concatenate(site),np.concatenate(context),counts


def geometry_kernel(pocket, descriptors, anchor_sim, atlas):
    """anchor_sim uses the aligned pocket kernel. Each atlas row is a real descriptor."""
    rows=[]
    for desc,s in zip(descriptors,anchor_sim,strict=True):
        if desc is None:
            desc=unit(np.exp(12*(s-s.max())) @ atlas)
        rows.append(desc)
    z=np.stack(rows)
    h=np.maximum(1.-z@z.T,0.)
    return normalize(.35*(np.exp(-3*h)+np.exp(-12*h))+.30*pocket)


def build(target_files,anchor_files):
    """Ordered target identifier -> NPZ file. Anchors are always appended separately."""
    if not target_files or set(anchor_files)!=set(ANCHORS):
        raise ValueError("Expected a target set and all three anchors")
    mat=substitution_matrices.load("BLOSUM62")
    aligner=PairwiseAligner()
    aligner.mode="local"
    aligner.substitution_matrix=mat
    aligner.open_gap_score=-11
    aligner.extend_gap_score=-1
    blosum=np.array([[mat[a,b] for b in AA] for a in AA])
    val,vec=np.linalg.eigh(np.exp(blosum/3))
    aa=np.vstack([unit(vec*np.sqrt(np.maximum(val,0))[None,:]),np.zeros((1,len(AA)))])
    paths=list(target_files.values())+[anchor_files[a] for a in ANCHORS]
    refs=[]
    for f in paths[-3:]:
        seq,_,core,_=read_record(f)
        if core is None:
            raise ValueError("Each reference requires coordinates or an observed histogram")
        lo,hi=window(core,len(seq))
        refs.append((seq[lo:hi],core[(core>=lo)&(core<hi)]-lo))
    features=[]
    desc=[]
    for f in paths:
        rec=read_record(f)
        features.append(alignment_features(rec,refs,aa,aligner))
        desc.append(rec[-1])
    full,site,context,counts=zip(*features)
    d=.85*gram(full)+.15*gram(counts)
    domain=normalize(.60*d+.40*d**2)
    p=normalize(.30*d+.45*gram(site)+.25*gram(context))
    g=geometry_kernel(p[:-3,:-3],desc[:-3],p[:-3,-3:],np.stack(desc[-3:]))
    return dict(targets=np.array(list(target_files)),domain=domain[:-3,:-3],
                pocket=p[:-3,:-3],geometry=g,
                observed_geometry=np.array([z is not None for z in desc[:-3]]))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    cfg=json.loads(args.manifest.read_text(encoding="utf-8"))
    def files(key):
        return {name:args.manifest.parent/path for name,path in cfg[key].items()}
    out=build(files("targets"),files("anchors"))
    with args.output.open("xb") as stream:
        np.savez_compressed(stream,**out)


if __name__=="__main__":
    main()
