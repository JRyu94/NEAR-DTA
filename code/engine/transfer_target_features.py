import numpy as np

ANCHORS = ("P00519", "P24941", "P31749")

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

def normalize_rows(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)

def gram(data):
    # The normalisation is per protein, independent of all other proteins.
    x = normalize_rows(np.asarray(data, np.float64).reshape(len(data), -1))
    return x @ x.T

def window(core, length):
    if core is None:
        return 0, length
    lo, hi = np.quantile(core, [.05, .95])
    return max(0, int(lo)-55), min(length, int(np.ceil(hi))+111)

def alphabet_features(matrix):
    # One fixed residue alphabet feature map. Exp(BLOSUM/3) emphasizes exact
    # matches while retaining conservative substitutions. Handle X/gaps as zero.
    blosum = np.array([[matrix[a,b] for b in ALPHABET] for a in ALPHABET])
    aa = np.exp(blosum / 3)
    eig, vec = np.linalg.eigh(aa)
    return np.vstack([normalize_rows(vec * np.sqrt(np.maximum(eig, 0))[None,:]),
                      np.zeros((1,len(ALPHABET)))])

def trigrams(seq, residue_ids):
    ids = np.asarray([residue_ids.get(a, 20) for a in seq], dtype=int)
    a,b,c = ids[:-2],ids[1:-1],ids[2:]
    valid=(a<20)&(b<20)&(c<20)
    return np.sqrt(np.bincount((a[valid]*20+b[valid])*20+c[valid],minlength=8000))

def align(anchor_sequence, sequence, query_window, aligner):
    lo,hi = query_window
    amap = np.full(len(anchor_sequence), -1, dtype=int)
    alignments = iter(aligner.align(anchor_sequence,sequence[lo:hi]))
    best = next(alignments, None)
    if best is not None:
        anchor_blocks, query_blocks = best.aligned
        for (a,b),(c,d) in zip(anchor_blocks, query_blocks):
            if b-a != d-c:
                raise ValueError("Inconsistent ungapped alignment segment")
            amap[a:b] = np.arange(c+lo,d+lo)
    return amap
