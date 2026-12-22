from functools import lru_cache

import numpy as np

from rdkit import Chem, rdBase

import specificity_features as structure

@lru_cache(maxsize=6)
def descriptors(drugs):
    return np.asarray([structure.properties(Chem.MolFromSmiles(s)) for s in drugs], dtype=float)
