import numpy as np

from scipy.optimize import minimize

import cold_profile_study as io

import local_panel

import panel_neighbors

import residual_panel

import transfer_study as parent

def base_predictions(kd, kt, y, mask, idx, kind):
    values=parent.learners(kd,kt,y,mask,idx,kind)
    target_similarity=(kt['pocket']+kt['domain'])*.5
    values.update(residual_panel.fit_predict(kd,target_similarity,y,mask,idx,'cpu'))
    values.update(local_panel.fit_predict(kd,kt,y,mask,idx,'cpu'))
    values['tree']=panel_neighbors.fit_predict(kd,kt,y,mask,idx,kind)
    if not all(np.isfinite(v).all() and v.shape==idx[0].shape for v in values.values()):
        raise ValueError('Invalid estimator prediction')
    return values

def weights(values,y):
    errors=np.column_stack(list(values.values()))-y[:,None]
    def objective(w):
        e=errors@w
        smooth=np.sqrt(e*e+.02**2)
        val=np.mean(e*e+.30*smooth)+.0005*w@w
        grad=errors.T@(2*e+.30*e/smooth)/len(y)+.001*w
        return val,grad
    n=errors.shape[1]
    result=minimize(objective,np.full(n,1./n),method='SLSQP',jac=True,bounds=[(0.,1.)]*n,
                  constraints=[dict(type='eq',fun=lambda w:w.sum()-1.,jac=lambda w:np.ones(n))],
                  options=dict(ftol=1e-11,maxiter=400))
    if not result.success:
        raise RuntimeError(result.message)
    w=result.x.clip(0.,1.)
    return w/w.sum()
