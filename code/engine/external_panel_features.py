import numpy as np

from Bio.Align import PairwiseAligner, substitution_matrices

from rdkit import Chem, DataStructs, rdBase

from rdkit.Chem import rdFingerprintGenerator as fp

import pocket_ligand_joint as joint

import transfer_target_features as seqfeat

def ligand_features(smiles):
    drugs=[Chem.MolFromSmiles(s) for s in smiles]
    generators=[(fp.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True),False),
                (fp.GetRDKitFPGenerator(fpSize=2048),False),
                (fp.GetMorganGenerator(radius=2,includeChirality=True,
                     atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen()),True),
                (fp.GetAtomPairGenerator(includeChirality=True),True)]
    result=joint.build_ligand_kernels(smiles)
    k=np.zeros((len(drugs),len(drugs)),dtype=np.float64)
    binary=[]
    for gen,sparse in generators:
        bits=[gen.GetSparseCountFingerprint(m) if sparse else gen.GetFingerprint(m) for m in drugs]
        if sparse:
            for i,b in enumerate(bits):
                k[i]+=.25*np.asarray(DataStructs.BulkTanimotoSimilarity(b,bits))
        else:
            binary.append(np.asarray([DataStructs.BulkTanimotoSimilarity(b,bits) for b in bits],dtype=np.float32))
            if len(binary)==2:
                k=.5*((binary[0]+binary[1])/2).astype(np.float64)
    result["kd"]=k.astype(np.float32)
    return result

def normalize(k):
    length=np.sqrt(np.diag(k))
    if (length<1e-6).any():
        raise ValueError("Degenerate target descriptors")
    out=(k+k.T)*.5/(length[:,None]*length[None,:])
    if not np.isfinite(out).all() or np.linalg.eigvalsh(out)[0]<-1e-5:
        raise ValueError("Invalid target Gram")
    return out

def target_features(sequences, cores, coords, embeddings):
    """Pass ordered maps including anchor:<accession> entries following the study targets."""
    from Bio.Align import PairwiseAligner, substitution_matrices
    anchor_keys=["anchor:"+a for a in seqfeat.ANCHORS]
    targets=[k for k in sequences if k not in anchor_keys]
    keys=targets+anchor_keys
    allseq=sequences
    anchors=[]
    for k in anchor_keys:
        lo,hi=seqfeat.window(cores[k],len(allseq[k]));positions=cores[k]
        anchors.append((allseq[k][lo:hi],positions[(positions>=lo)&(positions<hi)]-lo))
    blosum=substitution_matrices.load("BLOSUM62")
    aligner=PairwiseAligner();aligner.mode="local";aligner.substitution_matrix=blosum
    aligner.open_gap_score=-11;aligner.extend_gap_score=-1
    aa=seqfeat.alphabet_features(blosum)
    ids={a:i for i,a in enumerate(seqfeat.ALPHABET)}
    domain,sites,context,global_counts,details=[],[],[],[],{}
    for k in keys:
        seq=allseq[k]
        tokens=embeddings[k]
        if tokens.shape!=(len(seq),1280) or not np.isfinite(tokens).all():
            raise ValueError("Invalid residue ESM values")
        centered=seqfeat.normalize_rows(tokens-tokens.mean(0))
        code=np.asarray([ids.get(a,20) for a in seq])
        safe="".join(a if a in blosum.alphabet else "X" for a in seq)
        da,sa,ea,matches=[],[],[],[]
        for ref,pos in anchors:
            amap=seqfeat.align(ref,safe,seqfeat.window(cores[k],len(seq)),aligner)
            good=amap>=0;codes=np.full(len(ref),20)
            codes[good]=code[amap[good]]
            da.append((aa[codes]/np.sqrt(len(ref))).ravel())
            sa.append((aa[codes[pos]]/np.sqrt(len(pos))).ravel())
            site=amap[pos];present=site>=0
            emb=np.zeros((len(site),1280),dtype=np.float32)
            emb[present]=centered[site[present]]
            ea.append((emb/np.sqrt(len(site))).astype(np.float32).ravel())
            matches.append(int(present.sum()))
        domain.append(np.concatenate(da));sites.append(np.concatenate(sa));context.append(np.concatenate(ea))
        global_counts.append(seqfeat.trigrams(seq,ids))
    dg=.85*seqfeat.gram(domain)+.15*seqfeat.gram(global_counts)
    dom=normalize(.6*dg+.4*dg**2)
    pok=normalize(.30*dg+.45*seqfeat.gram(sites)+.25*seqfeat.gram(context))
    anchors_idx=np.arange(len(targets),len(keys))
    atlas_coords=np.stack([coords[k] for k in anchor_keys])
    numbers=[]
    for i,k in enumerate(targets):
        if coords[k] is not None:
            numbers.append(coords[k])
        else:
            sim=pok[i,anchors_idx];weights=np.exp(12*(sim-sim.max()))
            proxy=weights@atlas_coords;numbers.append(proxy/np.linalg.norm(proxy))
    z=np.stack(numbers);h=np.maximum(1-z@z.T,0)
    p=pok[:len(targets),:len(targets)]
    geometry=normalize(.35*(np.exp(-3*h)+np.exp(-12*h))+.30*p)
    return dict(domain=dom[:len(targets),:len(targets)],pocket=p,geometry=geometry)
