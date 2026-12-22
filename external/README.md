# Rebuild the Kd cohort and assign external roles

## From the October 2026 source archive

Use the three original panels from [the input reconstruction guide](../code/REPRODUCE.md). Preserve the relative paths in [inputs.csv](../data/inputs/inputs.csv). The study used a separate RDKit 2026.09.1 environment for Kd curation. Keep this separate from the training environment. The commands assume a fresh private output directory and run from the checkout root.

~~~sh
python -B external/curate_kd.py sources/BindingDB/BindingDB_All_202610_tsv.zip prepared curated
python -B external/external_roles.py curated/kd.jsonl curated/roles --davis curated/davis.jsonl
~~~

The first command checks the raw ZIP SHA-256, builds the union of panel identities from the original roles, screens full keys and linked documents, then aggregates exact positive Kd observations in pKd units. Ki contributes to identity checks and the document graph only. No Ki value supplies a label. The expected 28,590 observations yield 20,867 pairs. The complete private row digest must match before the program writes the two metadata files. Keep all these outputs local. The second command uses only the metadata. The paper reports the partial assay mapping check separately.

These tools reconstruct the cohort, five document folds and bidirectional transfer roles. They do not fit the external predictors, regenerate the third-party benchmark models or distribute assay records. The external score checker requires the corresponding machine-readable aggregate exports.

## Using the role builder on previously curated metadata

### Input

Use UTF-8 JSON Lines, one JSON object per distinct compound–sequence pair. Prepare the following fields exactly.

* Both inputs require `drug` (the first 14 uppercase letters of the InChIKey) and `seq` (the full uppercase amino acid sequence). Use consistent standardization across the two panels.
* BindingDB Kd also requires `docs`, a nonempty list of normalized strings prefixed with `doi:`, `pmid:` or `patent:`. Keep every linked identifier on a pooled pair. Case and punctuation affect the fold hash. Use the retained panel after the identity, provenance and overlap filters. Sort rows by connectivity and then by sequence to recover study row numbers.
* Davis also requires `role`, one of `train`, `valid` or `test` from the original curated Davis warm split. Include all three subsets. Keep the original within-role order if comparing against a stored query vector.

### Commands

Document folds require Python 3.9 or later and the standard library. Bidirectional transfer also uses NumPy and SciPy. The reference checks used NumPy 2.3.3 and SciPy 1.18.1. Choose a new output directory for each run. From the external directory run the following commands.

```sh
python external_roles.py kd.jsonl roles_document
python external_roles.py kd.jsonl roles_both --davis davis.jsonl
```

## Output and checks

`document_roles.csv` contains the test fold number (0–4), zero-based input row, role, exposure mode and zero-based citation component number. Co-occurring document IDs form connected components. The smallest ID in each component is hashed with the prefix `NEAR-document-v1|` using SHA-256, and the full big-endian integer modulo five defines its fold. Validation uses the next fold cyclically. A test pair receives `omit` if either partner occurs in validation and is absent from training. Validation and eligible test rows receive modes from the training partners alone.

`transfer_roles.csv` records the direction, panel, zero-based input row, role and destination exposure mode. The two panels must be pair-disjoint. Davis supplies its original warm roles. For the separate BindingDB source split, the program keeps a maximum bipartite matching and covers any remaining entities in training, then permutes available rows with seed 20261210. Source warm test rows are marked `unused`. Queries comprise all retained BindingDB pairs in one direction and only Davis warm test pairs in the other. Only the source training set defines exposure.

`counts.json` lists nonempty groups. Missing mode counts are zero. Expected test counts follow.

| Evaluation | Warm | Cold-drug | Cold-target | Cold-both |
|---|---:|---:|---:|---:|
| Document folds pooled | 459 | 13,999 | 374 | 5,115 |
| Davis to BindingDB Kd | 0 | 1,752 | 22 | 19,093 |
| BindingDB Kd to Davis | 344 | 1,343 | 666 | 2,548 |

The five document folds omit 920 test assignments in total. A zero count means no eligible queries. The role files refer to local input rows and should remain with the private data. Report aggregates only.
