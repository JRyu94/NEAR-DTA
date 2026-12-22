from collections import Counter

import numpy as np

from scipy import sparse

from scipy.spatial.distance import cdist

from rdkit import Chem, rdBase

from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator as fp

from rdkit.Chem.Scaffolds import MurckoScaffold

SCALES=np.array([120., 1.5, 30., 1.5, 2., 3., .25, 1.5, 1.5, 1.])

TERMS=("MW","logP","TPSA","HBD","HBA","rotatable_bonds","fraction_CSP3","aromatic_rings","aliphatic_rings","formal_charge")

def sparse_cosine(rows):
    # The token dictionary is an index only. Adding an unrelated molecule or
    # protein cannot change a pair's feature weights or normalization.
    dictionary={}
    col=[]; val=[]; indptr=[0]
    for row in rows:
        for key,n in row.items():
            col.append(dictionary.setdefault(key,len(dictionary)))
            val.append(np.sqrt(float(n)))
        indptr.append(len(col))
    mat=sparse.csr_matrix((val,col,indptr),shape=(len(rows),len(dictionary)),dtype=np.float64)
    norm=np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    mat=sparse.diags(1/np.maximum(norm,1e-12))@mat
    return (mat@mat.T).toarray()

def properties(mol):
    return [Descriptors.MolWt(mol),Crippen.MolLogP(mol),Descriptors.TPSA(mol),
            Lipinski.NumHDonors(mol),Lipinski.NumHAcceptors(mol),Lipinski.NumRotatableBonds(mol),
            Lipinski.FractionCSP3(mol),Lipinski.NumAromaticRings(mol),Lipinski.NumAliphaticRings(mol),
            Chem.GetFormalCharge(mol)]

def ligand_view(smiles):
    feature=fp.GetMorganGenerator(radius=3,includeChirality=True,
                atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen())
    atom=fp.GetMorganGenerator(radius=2,includeChirality=True)
    environments=[]; scaffolds=[]; ids=[]; desc=[]; acyclic=0
    for smi in smiles:
        mol=Chem.MolFromSmiles(smi)
        if mol is None or Chem.MolToSmiles(mol,isomericSmiles=True)!=smi:
            raise ValueError("Expected canonical isomeric SMILES")
        environments.append(feature.GetSparseCountFingerprint(mol).GetNonzeroElements())
        core=MurckoScaffold.GetScaffoldForMol(mol)
        if not core.GetNumAtoms():
            core=mol
            acyclic+=1
        scaffolds.append(atom.GetSparseCountFingerprint(core).GetNonzeroElements())
        ids.append(Chem.MolToSmiles(core,isomericSmiles=True))
        desc.append(properties(mol))
    sim_env=sparse_cosine(environments)
    sim_core=sparse_cosine(scaffolds)
    ids=np.asarray(ids)
    same=ids[:,None]==ids[None,:]
    x=np.asarray(desc,dtype=float)/SCALES
    similarity=np.exp(-.5*cdist(x,x,metric="sqeuclidean")/len(SCALES))
    return .40*sim_env+.25*sim_core+.10*same+.25*similarity,dict(
        scaffold_count=len(set(ids.tolist())),acyclic_whole_molecule_scaffold=acyclic,
        descriptor_names=TERMS,descriptor_fixed_scales=SCALES.tolist(),
        formula=".40 feature-Morgan r3 chiral sparse counts + .25 scaffold-Morgan r2 chiral sparse counts + .10 exact scaffold + .25 fixed-scale Gaussian physicochemistry. Sparse grams are square-root-count cosines.")

def context_features(sequences,pocket,anchor_sequences,anchor_cores):
    import torch
    from Bio.Align import PairwiseAligner, substitution_matrices
    from transfer_target_features import ANCHORS, align, window
    # Each local feature is indexed by anchor residue index, not residue name alone.
    groups=("AVILM","FYW","STNQ","KRH","DE","C","GP")
    chem={aa:i for i,g in enumerate(groups) for aa in g}
    matrix=substitution_matrices.load("BLOSUM62")
    aligner=PairwiseAligner()
    aligner.mode="local"; aligner.substitution_matrix=matrix
    aligner.open_gap_score=-11.;aligner.extend_gap_score=-1.
    reference=[]; sources={}
    for name in ANCHORS:
        sequence=anchor_sequences[name]
        centers=np.sort(anchor_cores[name])
        lo,hi=window(centers,len(sequence))
        centers=centers[(centers>=lo+2)&(centers<hi-2)]-lo
        if not len(centers):
            raise ValueError("Missing anchor center positions")
        reference.append((sequence[lo:hi],centers))
        sources[name]=len(centers)
    ctx=[]; coverage=[]
    for sequence in sequences:
        query="".join(a if a in matrix.alphabet else "X" for a in sequence)
        row=Counter(); ok=total=0
        for ai,(segment,pos) in enumerate(reference):
            amap=align(segment,query,(0,len(query)),aligner)
            for center in pos:
                for scale in (1,2):
                    total+=1
                    triple=amap[[center-scale,center,center+scale]]
                    # Reject gapped/incomplete local environments instead of
                    # representing them with a common artificial residue class.
                    if triple[0]<0 or not np.all(np.diff(triple)==scale):
                        continue
                    left,middle,right=(sequence[i] for i in triple)
                    if any(a not in chem for a in (left,middle,right)):
                        continue
                    row[(ai,int(center),scale,chem[left],middle,chem[right])]+=1
                    ok+=1
        ctx.append(row);coverage.append(ok/total)
    q=.75*np.square(coverage)
    a=np.sqrt(q);b=np.sqrt(1.-q)
    local=sparse_cosine(ctx)
    gram=a[:,None]*local*a[None,:]+b[:,None]*pocket*b[None,:]
    return gram,dict(anchors=sources,fully_aligned_context_fraction=coverage,
        min_median_max=np.quantile(coverage,[0,.5,1]).tolist(),
        formula="Fixed alternatives: anchor-position exact center residue and chemical flanks at +/-1,+/-2; square-root count cosine. Row-weighted PSD sum with prior pocket; local variance fraction .75*coverage^2.",
        limitations="Alignment of full benchmark sequence to each reference domain; this is a sequence context, not experimental contact or a certified assay construct. Multi-domain targets may yield one best local alignment.")
