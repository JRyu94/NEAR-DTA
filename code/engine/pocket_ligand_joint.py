import numpy as np

import torch

COMPONENTS = (
    ("circular", "domain", 1, 1, .30),
    ("pharmacophore", "geometry", 1, 1, .30),
    ("topology", "pocket", 1, 1, .25),
    ("circular", "pocket", 2, 2, .15),
)

RIDGE = .20

DRUG_MAIN = .40

TARGET_MAIN = .25

CG_TOLERANCE = 2.e-6

CG_MAX_ITERATIONS = 500

def _tanimoto(generator, molecules):
    from rdkit import DataStructs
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
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator as gen
    molecules = [Chem.MolFromSmiles(str(s)) for s in smiles]
    if not molecules or any(m is None or m.GetNumAtoms() == 0 for m in molecules):
        raise ValueError("Expected nonempty RDKit-readable molecular structures")
    circular_generators = (
        (.65, gen.GetMorganGenerator(radius=2, includeChirality=True, fpSize=2048)),
        (.35, gen.GetMorganGenerator(radius=3, includeChirality=True, fpSize=2048)),
    )
    pharmacophore_generators = (
        (.55, gen.GetMorganGenerator(radius=2, atomInvariantsGenerator=gen.GetMorganFeatureAtomInvGen(),
                                     includeChirality=True, fpSize=2048)),
        (.45, gen.GetAtomPairGenerator(atomInvariantsGenerator=gen.GetMorganFeatureAtomInvGen(),
                                      fpSize=2048, countSimulation=True)),
    )
    topology_generators = (
        (.60, gen.GetRDKitFPGenerator(maxPath=6, useBondOrder=True, fpSize=2048)),
        (.40, gen.GetAtomPairGenerator(includeChirality=True, fpSize=2048, countSimulation=True)),
    )
    output = {}
    for name, generators in (("circular",circular_generators),("pharmacophore",pharmacophore_generators),
                             ("topology",topology_generators)):
        gram = sum(weight*_tanimoto(generator, molecules) for weight,generator in generators)
        if not np.isfinite(gram).all() or not np.allclose(gram.diagonal(),1.):
            raise ValueError(f"Invalid ligand self-similarity for {name}")
        output[name] = gram.astype(np.float32, copy=False)
    return output

def _indexed_gram(raw, n, seen, device, center_target):
    source = torch.as_tensor(raw, dtype=torch.float64, device=device)
    if (source.shape != (n,n) or not torch.isfinite(source).all()
            or not torch.allclose(source, source.T, atol=2e-5, rtol=1e-5)):
        raise ValueError("Expected symmetric, finite, ordered entity Gram")
    lengths = source.diagonal()
    if torch.any(lengths <= 0):
        raise ValueError("Kernel diagonal must be positive")
    inv_norm = torch.rsqrt(lengths)
    cross = (source[:, seen] + source[seen].T)*.5 * inv_norm[:,None] * inv_norm[seen][None,:]
    if center_target:
        # Measure pocket contrast relative only to targets with training labels.
        # Preserve uncentered similarity as well as normalized centered variation.
        mu = cross.mean(1)
        grand_mean = mu[seen].mean()
        contrast = cross - mu[:, None] - mu[seen][None, :] + grand_mean
        inv_center = torch.rsqrt((1 - 2*mu + grand_mean).clamp_min(1e-8))
        cross = .60*cross + .40*contrast*inv_center[:,None]*inv_center[seen][None,:]
    return cross

def _posterior(drug, protein, obs, rhs, weights):
    """Masked dual KRR. The full-grid inverse of an average kernel preconditions CG."""
    norm = torch.linalg.vector_norm(rhs)
    if norm.item() == 0:
        return torch.zeros_like(rhs)
    n = drug.shape[1]
    drug_average = (weights[:,None,None] * drug).sum(0)
    target_average = (weights[:,None,None] * protein).sum(0)
    drug_vals, dv = torch.linalg.eigh(drug_average)
    target_vals, tv = torch.linalg.eigh(target_average)
    denom = drug_vals.clamp_min(0)[:,None]*target_vals.clamp_min(0)[None,:] + RIDGE
    left = drug.reshape(-1,n)

    def apply(x):
        partial = (left @ x).reshape(len(weights),n,x.shape[1])
        cov = (torch.bmm(partial, protein) * weights[:,None,None]).sum(0)
        return cov.masked_fill(~obs,0.) + RIDGE*x

    def precondition(r):
        coef = (dv.T @ r @ tv) / denom
        return (dv @ coef @ tv.T).masked_fill(~obs,0.)

    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    z = precondition(residual)
    direction = z.clone()
    rz = (residual*z).sum()
    for _ in range(CG_MAX_ITERATIONS):
        step_k = apply(direction)
        curvature = (direction*step_k).sum()
        if not torch.isfinite(curvature) or curvature <= 0:
            raise RuntimeError("The joint kernel CG lost positive curvature")
        step = rz / curvature
        x += step*direction
        residual -= step*step_k
        if torch.linalg.vector_norm(residual) <= CG_TOLERANCE*norm:
            if torch.linalg.vector_norm(rhs-apply(x)) <= 1.1*CG_TOLERANCE*norm:
                return x
        z = precondition(residual)
        next_rz = (residual*z).sum()
        direction = z + (next_rz/rz)*direction
        rz = next_rz
    ratio = (torch.linalg.vector_norm(rhs-apply(x))/norm).item()
    raise RuntimeError(f"Joint structural kernel did not converge, relative residual {ratio:g}")

@torch.no_grad()
def fit_predict(ligand_kernels, target_kernels, y, mask, query_idx, device):
    """Fit one model using TRAIN cells and predict an ordered vector of held-out cells.

    Ordered ligand Grams come from build_ligand_kernels. The required target Grams
    are domain sequence, aligned pocket sequence and pocket geometry. y and mask
    are [n_ligands, n_targets]. query_idx is a tuple of aligned 1D index arrays.
    """
    membership = torch.as_tensor(mask, device=device)
    if (membership.ndim != 2 or tuple(y.shape) != tuple(membership.shape)
            or membership.dtype != torch.bool or not membership.any() or len(query_idx)!=2):
        raise ValueError("Require matched [drug,target] labels and explicit Boolean TRAIN membership")
    d,t = membership.shape
    qi,qj = (torch.as_tensor(index,device=device,dtype=torch.int64) for index in query_idx)
    if (qi.ndim != 1 or qi.shape != qj.shape or torch.any((qi<0)|(qi>=d)|(qj<0)|(qj>=t))
            or membership[qi,qj].any()):
        raise ValueError("Invalid query IDs or overlap with TRAIN")
    train_d,train_t = membership.nonzero(as_tuple=True)
    seen_d = torch.where(membership.any(1))[0]
    seen_t = torch.where(membership.any(0))[0]
    if isinstance(y,torch.Tensor):
        labels = y[train_d.to(y.device),train_t.to(y.device)].to(device=device,dtype=torch.float64)
    else:
        labels = torch.as_tensor(y[train_d.cpu().numpy(),train_t.cpu().numpy()],
                                 device=device,dtype=torch.float64)
    if not torch.isfinite(labels).all():
        raise ValueError("TRAIN labels must be finite")
    mean = labels.mean()
    obs = membership[seen_d][:,seen_t]
    rhs = torch.zeros(obs.shape,device=device,dtype=torch.float64)
    rhs[obs] = labels-mean

    dk = {k:_indexed_gram(ligand_kernels[k],d,seen_d,device,False)
          for k in ("circular","pharmacophore","topology")}
    tk = {k:_indexed_gram(target_kernels[k],t,seen_t,device,True)
          for k in ("domain","pocket","geometry")}
    drug_cross = []
    target_cross = []
    for ligand,pocket,drug_power,protein_power,_ in COMPONENTS:
        # Constant feature coordinates add separate drug/target main effects.
        drug_cross.append(dk[ligand].pow(drug_power) + TARGET_MAIN)
        target_cross.append(tk[pocket].pow(protein_power) + DRUG_MAIN)
    train_drug = torch.stack([v[seen_d] for v in drug_cross])
    train_target = torch.stack([v[seen_t] for v in target_cross])
    weights = torch.tensor([x[4] for x in COMPONENTS],device=device,dtype=torch.float64)
    dual = _posterior(train_drug, train_target, obs, rhs, weights)
    pred = mean.expand(len(qi)).clone()
    for w,dl,pt in zip(weights,drug_cross,target_cross):
        pred += w * (dl @ dual @ pt.T)[qi,qj]
    if not torch.isfinite(pred).all():
        raise RuntimeError("Nonfinite affinity in joint structural readout")
    return pred.cpu().numpy()
