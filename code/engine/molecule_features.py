"""Label-free molecular kernels shared by the preprocessing and modeling environments.

The implementation is isolated so the historical 2D fingerprint producer can
run without a Torch, scikit-learn or BioPython installation.
"""
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as fp


def _tanimoto(generator, molecules):
    # Negligible storage for fingerprints; the output Gram is reused across folds.
    fps = [generator.GetFingerprint(mol) for mol in molecules]
    matrix = np.empty((len(fps), len(fps)), dtype=np.float32)
    for i, fp in enumerate(fps):
        row = DataStructs.BulkTanimotoSimilarity(fp, fps[:i+1])
        matrix[i, :i+1] = row
        matrix[:i+1, i] = row
    return matrix

def build_ligand_kernels(smiles):
    """Return three structure-only float32 Grams in the supplied SMILES order."""
    molecules = [Chem.MolFromSmiles(str(s)) for s in smiles]
    if not molecules or any(m is None or m.GetNumAtoms() == 0 for m in molecules):
        raise ValueError("Expected nonempty RDKit-readable molecular structures")
    circular_generators = (
        (.65, fp.GetMorganGenerator(radius=2, includeChirality=True, fpSize=2048)),
        (.35, fp.GetMorganGenerator(radius=3, includeChirality=True, fpSize=2048)),
    )
    pharmacophore_generators = (
        (.55, fp.GetMorganGenerator(radius=2, atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen(),
                                     includeChirality=True, fpSize=2048)),
        (.45, fp.GetAtomPairGenerator(atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen(),
                                      fpSize=2048, countSimulation=True)),
    )
    topology_generators = (
        (.60, fp.GetRDKitFPGenerator(maxPath=6, useBondOrder=True, fpSize=2048)),
        (.40, fp.GetAtomPairGenerator(includeChirality=True, fpSize=2048, countSimulation=True)),
    )
    output = {}
    for name, generators in (("circular",circular_generators),("pharmacophore",pharmacophore_generators),
                             ("topology",topology_generators)):
        gram = sum(weight*_tanimoto(generator, molecules) for weight,generator in generators)
        if not np.isfinite(gram).all() or not np.allclose(gram.diagonal(),1.):
            raise ValueError(f"Invalid ligand self-similarity for {name}")
        output[name] = gram.astype(np.float32, copy=False)
    return output


def ligand_features(smiles):
    drugs=[Chem.MolFromSmiles(s) for s in smiles]
    generators=[(fp.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True),False),
                (fp.GetRDKitFPGenerator(fpSize=2048),False),
                (fp.GetMorganGenerator(radius=2,includeChirality=True,
                     atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen()),True),
                (fp.GetAtomPairGenerator(includeChirality=True),True)]
    result=build_ligand_kernels(smiles)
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
