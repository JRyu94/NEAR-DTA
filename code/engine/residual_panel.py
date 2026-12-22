import numpy as np

import torch

CONFIG = dict(
    rank=24, als_iterations=24, factor_penalty=5., bias_penalty=3., seed=20261204,
    structure_ridge=.30, entity_prior_count=4.,
    drug_overlap_prior=12., target_overlap_prior=32., response_similarity_weight=.65,
    drug_neighbors=40, target_neighbors=16, weight_power=4, residual_prior_mass=1.25,
)

def _fit_entity(effects, labels, seen):
    # effects contains the other entities' biases and factors. Unmeasured
    # responses contribute neither to the right-hand side nor to the Gram.
    features = torch.cat((torch.ones_like(effects[:, :1]), effects[:, 1:]), dim=1)
    width = features.shape[1]
    outer = features[:, :, None] * features[:, None, :]
    normal = (seen @ outer.reshape(len(effects), -1)).reshape(-1, width, width)
    penalty = labels.new_full((width,), CONFIG["factor_penalty"])
    penalty[0] = CONFIG["bias_penalty"]
    normal.diagonal(dim1=-2, dim2=-1).add_(penalty)
    rhs = (labels - seen * effects[:, 0]) @ features
    return torch.cholesky_solve(rhs.unsqueeze(-1), torch.linalg.cholesky(normal)).squeeze(-1)

def _structure_cross(kernel, train, count, center, device):
    k = torch.as_tensor(kernel, device=device, dtype=torch.float64)
    if k.shape != (count, count) or not torch.isfinite(k).all() or not torch.allclose(k,k.T,atol=1e-6,rtol=1e-5):
        raise ValueError("Expected finite symmetric structural kernel matching the entity axis")
    cross = k[:,train]
    diag = k.diagonal()
    if center:
        mean = cross.mean(1)
        offset = mean[train].mean()
        cross = cross - mean[:,None] - mean[train][None,:] + offset
        diag = diag - 2*mean + offset
    length = diag.clamp_min(1e-10).sqrt()
    return cross / (length[:,None] * length[train][None,:])

def _extend(effects, cross, train, counts):
    # Noise on the fitted latent factors increases for sparsely measured
    # entities. For a known entity, shrink its fitted factors toward their
    # leave-one-out structural prediction; unseen factors are interpolated.
    normal = cross[train].clone()
    prior = CONFIG["entity_prior_count"]
    normal.diagonal().add_(CONFIG["structure_ridge"] * (1 + prior / counts.double()))
    root = torch.linalg.cholesky(normal)
    center = (counts[:,None] * effects).sum(0) / counts.sum()
    alpha = torch.cholesky_solve((effects-center).double(),root)
    all_effects = center.double() + cross @ alpha
    inverse_diagonal = torch.cholesky_inverse(root).diagonal()
    leave_one_out = effects.double() - alpha / inverse_diagonal[:,None]
    shrink = (prior / (counts+prior))[:,None]
    all_effects[train] = (1-shrink)*effects + shrink*leave_one_out
    return all_effects.float()

def _neighborhood(cross, train, response, observed, top_k, overlap_prior):
    # Pairwise correlations use only phenotypes measured in BOTH entities.
    # Missing values in response are zero only for the masked matrix products.
    k = cross.float().clamp(0., 1.)
    overlaps = observed @ observed.T
    numer = response @ response.T
    ss = response.square() @ observed.T
    denom = (ss * ss.T).sqrt().clamp_min(1e-9)
    corr = (numer / denom).clamp(0., 1.)
    mix = CONFIG["response_similarity_weight"] * overlaps / (overlaps + overlap_prior)
    k[train] = (1-mix)*k[train] + mix*corr
    k[train, torch.arange(len(train), device=train.device)] = 0.
    # Stable sorting makes ties reproducible. All neighbor indices are TRAIN
    # entities, regardless of which additional query entities share the call.
    keep = torch.argsort(k, dim=1, descending=True, stable=True)[:,:min(top_k,len(train))]
    return torch.zeros_like(k).scatter_(1,keep,k.gather(1,keep).pow(CONFIG["weight_power"]))

@torch.no_grad()
def fit_predict(kd, kt, y, mask, idx, device):
    """Return float64 'factor' and 'local' prediction vectors in query-pair order."""
    if y.ndim != 2 or mask.shape != y.shape or len(idx)!=2:
        raise ValueError("Expected a complete entity roster and a [drug,target] observation mask")
    adm = torch.as_tensor(mask,device=device)
    if adm.dtype != torch.bool or not adm.any():
        raise ValueError("Nonempty Boolean TRAIN mask required")
    nd,nt = y.shape
    qd,qt = (torch.as_tensor(i,device=device,dtype=torch.long) for i in idx)
    if (qd.ndim!=1 or qt.shape != qd.shape or torch.any((qd<0)|(qd>=nd)|(qt<0)|(qt>=nt))):
        raise ValueError("Invalid query indices")
    if isinstance(y, torch.Tensor):
        values = y[adm.to(y.device)].to(device=device,dtype=torch.float64)
    else:
        mask_cpu = adm.cpu().numpy()
        values = torch.as_tensor(np.asarray(y)[mask_cpu],device=device,dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("All TRAIN observations must be finite")
    mean, scale = values.mean(), values.std(unbiased=False)
    if scale.item() <= 1e-12:
        result = mean.expand(len(qd)).cpu().numpy().copy()
        return {"factor":result, "local":result.copy()}
    drugs = torch.where(adm.any(1))[0]
    targets = torch.where(adm.any(0))[0]
    known = adm[drugs][:,targets]
    response = torch.zeros(known.shape, device=device, dtype=torch.float32)
    response[known] = ((values-mean)/scale).float()
    seen = known.float()
    rank = min(CONFIG["rank"],len(drugs),len(targets))
    g = torch.Generator(device="cpu").manual_seed(CONFIG["seed"])
    t = (torch.randn(len(targets),rank+1,generator=g) * .05).to(device)
    t[:,0] = 0.
    for _ in range(CONFIG["als_iterations"]):
        d = _fit_entity(t,response,seen)
        t = _fit_entity(d,response.T,seen.T)
    ds = _structure_cross(kd,drugs,nd,False,device)
    ts = _structure_cross(kt,targets,nt,True,device)
    du = _extend(d,ds,drugs,seen.sum(1))
    tv = _extend(t,ts,targets,seen.sum(0))
    factor = du[:,0,None] + tv[:,0][None,:] + du[:,1:] @ tv[:,1:].T
    centered = (response-d[:,0,None]-t[:,0][None,:]).masked_fill(~known,0.)
    wd = _neighborhood(ds,drugs,centered,seen,CONFIG["drug_neighbors"],CONFIG["drug_overlap_prior"])
    wt = _neighborhood(ts,targets,centered.T,seen.T,CONFIG["target_neighbors"],CONFIG["target_overlap_prior"])
    residual = (response-factor[drugs][:,targets]).masked_fill(~known,0.)
    dr, dw = wd @ residual, wd @ seen
    tr, tw = residual @ wt.T, seen @ wt.T
    # When neither side has direct observations, the two-axis term can still
    # interpolate from observed training pairs near both query entities.
    wd_norm = wd / wd.sum(1,keepdim=True).clamp_min(1.)
    wt_norm = wt / wt.sum(1,keepdim=True).clamp_min(1.)
    num = wd_norm @ residual @ wt_norm.T
    mass = wd_norm @ seen @ wt_norm.T
    num[:,targets] += dr
    mass[:,targets] += dw
    num[drugs,:] += tr
    mass[drugs,:] += tw
    base = factor[qd,qt].double()
    correction = (num[qd,qt]/(mass[qd,qt]+CONFIG["residual_prior_mass"])).double()
    outputs = {"factor":base, "local":base+correction}
    if not all(torch.isfinite(v).all() for v in outputs.values()):
        raise RuntimeError("Nonfinite collaborative prediction")
    return {k:(mean+scale*v).cpu().numpy() for k,v in outputs.items()}
