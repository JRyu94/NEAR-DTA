# Reconstructing the NEAR-DTA partitions

Run `partitions.py` on **private copies** of the source files to recover the original 12 development conditions and the 12 partition-sensitivity conditions. No network, GPU, model fitting, affinity deserialization or supplied predictions are required. The script reconstructs ordered integer pair indices. BindingDB document folds, response processing and feature construction are outside its scope.

## Inputs and environment

Use the source manifest in Additional file 1, section S11 (`data/inputs/inputs.csv`) and acquisition instructions in `data/inputs/DATA_SOURCES.md`. Save files as `relative_path` under one private directory. This script checks only the eight input files needed to reconstruct roles. Other source files in the manifest support response and provenance checks.

| Panel | Required manifest IDs |
|---|---|
| Davis | `davis_drugs_curated`, `davis_proteins_curated`, `davis_drug_protein_affinity_curated`, `davis_train_fold_setting1`, `davis_test_fold_setting1` |
| KIBA | `kiba_table`, `kiba_proteins` |
| Metz | `metz_pairs` |

The CPU reconstruction was verified with Python 3.13.11, NumPy 2.3.5 and RDKit 2025.09.5. KIBA additionally requires Python's lzma module, scikit-learn 1.8.0 and PyTorch 2.10.0 (CPU build). The original panel preprocessing used RDKit 2025.09.6. Ordered index checks passed with the reproduction environment. Different package versions may alter canonicalization or permutation order.

## Run locally

Extract the code and data in sibling `code` and `data` folders. From `code`, choose a new private output directory. The script refuses to overwrite existing files.

```sh
python -B partitions.py private-sources private-index
```

To reconstruct a subset, repeat `--dataset` as needed. To specify a different manifest directory, use `--inputs`.

```sh
python -B partitions.py private-sources private-subset --dataset davis --dataset metz --inputs ../data/inputs
```

One archive per dataset contains 25 two-column int32 arrays. The columns are zero-based compound and target indices, in that order.

- `source_rows` maps each zero-based source row to its two indices. Row order follows the curated Davis pair CSV, the decompressed KIBA CSV or the Metz text file. CSV headers are excluded. This array retains repeated keys.
- `{cohort}__{setting}__{role}` contains the retained distinct pairs in lexicographic index order. Cohort names are `original` and `sensitivity`. Settings are `warm`, `cold_drug`, `cold_target` and `cold_both`. Roles are `train`, `valid` and `test`. A missing pair is omitted in that setting. Join source rows by both indices and aggregate repeated measurements only as described in the source notes.
- Drug indices follow sorted canonical isomeric SMILES. Davis and Metz target indices follow sorted sequence hash keys. KIBA target indices follow the complete sorted 229-key sequence dictionary, including its single unmeasured entry. Only the 228 observed KIBA targets participate in allocation.

```python
import numpy as np

with np.load("private-index/davis.npz", allow_pickle=False) as panel:
    test = panel["original__cold_drug__test"]
    print(test.shape)  # (6062, 2)
```

## Verification and interpretation

The original assignments preserve the provider warm split adaptations, collision filtering and training-partner checks described in the source notes. The sensitivity partition draws held-out pairs or identifiers only from the corresponding original training pool. Allocation sizes use the complete observed roster. Remaining eligible and ineligible identifiers enter training. Cold-both retains only pairs with matching drug and target roles. The sensitivity analysis reuses the same panels and cannot establish independent external validation.

Before writing a panel, the script compares SHA-256 against a digest computed from archived role indices. The hash concatenates the little-endian signed 32-bit index vectors in the order of cohort, setting and role listed above, then the compound vector followed by the target vector. The `source_rows` lookup and archive metadata are excluded. All 144 role vectors (24 conditions × 3 roles × 2 axes) matched element for element in the local verification. These checks cover role identities and order only. Keep generated indices private and observe provider terms.
