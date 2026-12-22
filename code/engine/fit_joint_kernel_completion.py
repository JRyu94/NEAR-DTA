import numpy as np

def chemical_kernel(channels):
    names = ("circular", "pharmacophore", "topology")
    return sum(np.asarray(channels[k], dtype=np.float64) for k in names) / len(names)
