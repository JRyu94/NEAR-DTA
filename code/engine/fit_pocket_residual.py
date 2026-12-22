import numpy as np

def projection(arms, weights, transfer=None, chemical=None):
    """Return the prior panel forecast with only unrefittable geometry mass removed."""
    names = weights["components"]
    w = dict(zip(names,weights["weights"]))
    if transfer is None:
        return np.column_stack([arms[k] for k in names])@weights["weights"], np.zeros_like(arms[names[0]])
    f = weights["fraction"]
    legacy = (1.-f)+f*w["previous"]
    rho = transfer["transfer_weight"]
    tr = np.column_stack([arms[k] for k in transfer["components"]])@transfer["inner_weights"]
    value = legacy*rho*tr
    for name in names:
        if name!="previous":
            value += f*w[name]*arms[name]
    if chemical is None:
        omitted = np.full_like(tr,legacy*(1.-rho))
    else:
        chem,geo = chemical
        value += legacy*(1.-rho)*(1.-geo)*chem
        omitted = legacy*(1.-rho)*geo
    if not np.all((omitted>=0.) & (omitted<1.)):
        raise ValueError("Historical geometry leaves no identifiable cross-fit anchor")
    return value/(1.-omitted), omitted
