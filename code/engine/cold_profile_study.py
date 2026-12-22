import hashlib

import numpy as np

from rdkit import Chem, DataStructs, rdBase

from rdkit.Chem import rdFingerprintGenerator

import cold_profile_kernel as kernel

import cold_profile_neural as neural

ARMS = ("separate", "profile", "neural")

def role(drug):
    return int(hashlib.sha256(("cold-profile-20261204|" + drug).encode()).hexdigest()[:12], 16) % 5

def scores(y, prediction):
    error = prediction - y
    return dict(n=len(y), mse=float(np.mean(error**2)), mae=float(np.mean(np.abs(error))))

def weights(y, p, sim):
    w = np.asarray([(i,j,20-i-j) for i in range(21) for j in range(21-i)], dtype=float) / 20
    def loss(rows):
        e = p[rows] - y[rows, None]
        return np.einsum("ij,jk,ik->i", w, e.T @ e / len(e), w)
    global_loss = loss(np.ones(len(y),dtype=bool))
    out = []
    for group in (sim < .4, sim >= .4):
        objective = global_loss if group.sum() < 100 else (group.sum()*loss(group) + 500*global_loss)
        out.append(w[np.argmin(objective)].tolist())
    return out

def mix(p, sim, w):
    return np.sum(p * np.asarray(w)[(sim >= .4).astype(int)], axis=1)

def fingerprints(drugs):
    generators = [rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True),
                  rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)]
    molecules = [Chem.MolFromSmiles(s) for s in drugs]
    bits, grams = [], []
    for generator in generators:
        fps = [generator.GetFingerprint(mol) for mol in molecules]
        features = np.zeros((len(drugs), 2048), dtype=np.uint8)
        sim = np.empty((len(drugs), len(drugs)), dtype=np.float32)
        for i, fp in enumerate(fps):
            DataStructs.ConvertToNumpyArray(fp, features[i])
            sim[i] = DataStructs.BulkTanimotoSimilarity(fp, fps)
        bits.append(features)
        grams.append(sim)
    return dict(bits=np.concatenate(bits, axis=1), morgan=grams[0], gram=(grams[0]+grams[1])/2)
