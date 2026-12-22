# NEAR-DTA protein features

For the study workflow start with [source preparation](SOURCES.md). It maps the public structures, encodes the sequences and writes local tensor records. Then use [protein_rebuild.py](../code/protein_rebuild.py) for all four protein features, including the panel-specific KIBA calculations.

The standalone code below computes three kernels on CPU from prepared protein records. It reads no affinity labels. The caller supplies mapped pocket membership and residue inputs.

## Run

Use Python 3.11 or 3.12, NumPy and Biopython 1.83. Run the synthetic smoke test first.

```sh
python test_protein.py
python protein_kernels.py manifest.json kernels.npz
```

Use a new output filename. Input paths are relative to the JSON file. Supply the three kinase anchors ABL1, CDK2 and AKT1 with their mapped pockets even if they also appear among the targets.

```json
{
  "anchors": {"P00519":"ABL1.npz","P24941":"CDK2.npz","P31749":"AKT1.npz"},
  "targets": {"t1":"target1.npz","t2":"target2.npz"}
}
```

Use NumPy NPZ records with the following fields and no object arrays.

* `sequence` is a scalar Unicode string containing the native input sequence, in uppercase.
* `tokens` is the float32 matrix of shape (sequence length, 1280) from frozen facebook/esm2_t33_650M_UR50D, revision 08e4846e537177426273712802403f7ba8261b6c. The original workflow used evaluation mode, final hidden states, one token per residue, no special tokens in the output. The optional helper `embed(sequence, infer)` accepts a callable returning this matrix per window and averages overlaps. Windows contain at most 1,000 residues with a stride of 872.
* For a mapped pocket, supply `index` (unique zero-based sequence positions), `ca` (matching C-alpha coordinates in angstroms, shape m by 3), `region` (0 for ATP core, 1 for DFG extension, 2 for shell) and `confidence` (per-residue confidence in [0,1]). All four fields must use the same residue order. Alternatively supply `core` (zero-based ATP core positions) and `descriptor` (the 8,640-element output of the histogram function). Check the sequence, chain, numbering, C-alpha mapping and construct flags before admitting coordinates.
* For a proxy, omit all pocket fields. The program uses full-sequence alignment and interpolates the three anchor histograms using normalized exponential weights derived from pocket similarity. An incompatible sequence or unresolved alias must never be silently assigned a structure.

The output arrays are `targets` in JSON insertion order, `domain`, `pocket`, `geometry` and a Boolean `observed_geometry` flag. The three symmetric matrices have one row and column per target. Preserve row identities when joining them to other features. This module does not compute auxiliary target covariates or final model predictions. The synthetic test checks implementation behavior only. Exact regeneration of the study matrices requires the original sequence, token and pocket inputs. The KIBA geometry cache originally retained the unit diagonal to floating-point precision. The portable version normalizes all diagonals explicitly.
