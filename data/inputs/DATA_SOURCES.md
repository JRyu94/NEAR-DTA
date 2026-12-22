# NEAR-DTA affinity inputs and partitions

[inputs.csv](inputs.csv) identifies the exact upstream files, versions, purposes and SHA-256 digests. These are the assay tables, identity mappings, source partitions and audit records. Model features, fitted predictors and predictions are separate artifacts. A matching input checksum establishes file identity only.

## Obtaining and checking the files

1. Create a private data directory. Obtain the files from the `upstream_url` column under the source providers' terms. Save each below that directory as `relative_path`, including subdirectories. Use raw downloads with original bytes and keep archives compressed. For example, the curated Davis sequence file is `Davis-Dataset-for-DTA-Prediction/proteins.csv`.
2. Extract the code and data bundles side by side. From the companion `code/` directory run the standard-library checker with Python 3.9 or later, including `lzma`. Substitute your own root directory.

```sh
python verify_inputs.py /path/to/private-data
python verify_inputs.py /path/to/private-data --dataset davis --dataset kiba
```

3. A missing or different file returns a nonzero status. The checker reads locally, never loads pickles and performs no network requests. It checks all selected files including audit sources. The Metz text file is normalized from CRLF to LF for both byte count and hash. For KIBA the checker also verifies the decompressed CSV against `member_sha256`. If a dated archive has moved, request that release from the provider and check its digest before proceeding. A newer release may change both cohort membership and outcomes.

## Sources and analysis units

| Panel | Score | Compounds | Targets | Distinct eligible pairs |
|---|---|---:|---:|---:|
| Davis | pKd | 68 | 433 | 29,444 |
| KIBA | Released KIBA score | 2,068 | 228 | 117,492 |
| Metz | pKi | 1,423 | 170 | 35,259 |
| BindingDB Kd | Median pKd | 14,228 | 1,527 | 20,867 |

Each panel retains its own response scale. The three development panels use RDKit 2025.09.6 canonical isomeric SMILES and exact target sequences. The supplied sequences represent protein contexts and do not certify experimental constructs. BindingDB groups compounds by the first 14 InChIKey characters and requires agreement on a full key. Counts describe the observed roster before partition restrictions.

**Davis.** The [measurement study](https://doi.org/10.1038/nbt.1990) underlies the benchmark. Use the [DeepDTA distribution](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623/data/davis) for the 68 × 442 Kd matrix, index order and warm fold IDs. The [curated Davis release](https://github.com/dingyan20/Davis-Dataset-for-DTA-Prediction/tree/af57cf7c7ec5f10334689bf9a15763c86ef96d24) supplies the 433 retained protein indices and sequences, isomeric SMILES and pair index table. Use the original zero-based indices in the curated table to access `Y`. Check compound IDs and compare curated affinities with `9 − log10(Kd in nM)` to absolute tolerance 2 × 10⁻⁷. Score 10,000 nM entries as 5 under the benchmark convention. This boundary does not resolve the underlying measurement. Only deserialize `Y` from a trusted source after verification.

**KIBA.** [Tang et al.](https://doi.org/10.1021/ci400709d) describe the integrated score. Read `compound_iso_smiles`, `target_key` and `affinity` in the original CSV order from [DMFF-DTA](https://github.com/hehh77/DMFF-DTA/tree/59a56c667f105f693e6938539ace0e254dfb8722). Join full sequences by target key from [DeepDTA](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623/data/kiba). The 118,083 source rows give 117,492 distinct canonical compound–target keys. The sequence dictionary has 229 entries, of which 228 occur in these measurements. Keep the supplied affinity scale. Within each retained role use the arithmetic mean of duplicate responses.

**Metz.** The [TSEDTA distribution](https://github.com/SunXu24Math/TSEDTA/blob/09dbaa4ecbe10e349bd357c501b9df40dd3f2968/data/Metz.txt) supplies substance ID, kinase name, SMILES, sequence and pKi. Check the numeric values against the first sheet of the [primary study's supplementary workbook](https://doi.org/10.1038/nchembio.530). Match the kinase column and canonical structure after checking the named substance ID. Of 35,259 values, 35,220 match the named row and 39 match another row for the identical canonical structure. Blank and inequality-qualified cells provide no numeric label.

**BindingDB Kd.** The [database article](https://doi.org/10.1093/nar/gkae1075) describes the resource. The [October 2026 download](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp) fixes the snapshot. Use `BindingDB_All.tsv` from the dated All archive for cohort construction. The two smaller archives support only a subsequent provenance check. They do not define folds or supply model features.

1. Use single-chain rows with a standard amino-acid sequence, nonempty SMILES, valid full InChIKey syntax and a positive, finite, unqualified numeric concentration in nM. Screen the Kd and Ki fields for identity ambiguity and linked documents. Only Kd observations provide responses. Discard connectivities associated with multiple full keys across eligible rows.
2. Exclude pairs shared with the union of the three development panels across all original roles using connectivity and exact sequence. Seed a blocked document set from all matching single-chain rows, including qualified values. Normalize DOI, positive PMID and patent identifiers. Expand aliases transitively through identifiers co-reported on eligible records. For each remaining Kd pair, keep documented measurements only and reject the entire pair if any of these records intersects the blocked set.
3. For each connectivity, select the lexicographically smallest source SMILES among eligible non-panel rows before document filtering. Require a nonempty RDKit 2026.09.1 molecule and an exact full-key match. Of 49,702 candidate Kd pairs with identifiers, 745 failed unique-key screening, 9,177 were blocked by document, 44 failed parsing and 18,869 failed full-key agreement. For each retained pair, take the median of the individual `9 − log10(Kd in nM)` values. The 28,590 records yield 20,867 pairs. Multiple records may refer to the same experiment.

## Original development partitions

Roles are assigned independently within each panel. Warm requires both partners in training. Cold-drug requires only the target, cold-target only the drug, and cold-both neither. Remove validation and test pairs missing required training partners. For cold-both keep only train/train, validation/validation and test/test combinations. Omitted counts below include all discarded distinct keys relative to the panel total. Never sum test counts across settings as unique observations.

| Panel | Setting | Train | Validation | Test | Omitted |
|---|---|---:|---:|---:|---:|
| Davis | Warm | 19,648 | 4,895 | 4,901 | 0 |
| Davis | Cold-drug | 20,784 | 2,598 | 6,062 | 0 |
| Davis | Cold-target | 20,604 | 2,924 | 5,916 | 0 |
| Davis | Cold-both | 14,544 | 258 | 1,218 | 13,424 |
| KIBA | Warm | 82,136 | 11,709 | 23,422 | 225 |
| KIBA | Cold-drug | 82,288 | 11,506 | 23,698 | 0 |
| KIBA | Cold-target | 83,901 | 10,108 | 23,483 | 0 |
| KIBA | Cold-both | 58,888 | 1,000 | 4,810 | 52,794 |
| Metz | Warm | 24,681 | 3,512 | 7,025 | 41 |
| Metz | Cold-drug | 24,506 | 3,376 | 7,377 | 0 |
| Metz | Cold-target | 23,794 | 3,601 | 7,808 | 56 |
| Metz | Cold-both | 16,574 | 334 | 1,675 | 16,676 |

- **Davis warm.** Map the original matrix index `442 × drug_index + protein_index` to DeepDTA setting 1. Use the outer test list, the first inner fold for validation and the other four folds for training. Restrict these roles to the curated roster.
- **KIBA warm.** Follow the [DMFF-DTA warm recipe](https://github.com/hehh77/DMFF-DTA/blob/59a56c667f105f693e6938539ace0e254dfb8722/main.py) on all 118,083 rows. Use the first split of scikit-learn `KFold(5, shuffle=True, random_state=0)`. In the ordered outer training subset use PyTorch `random_split` with generator seed 0 and lengths 82,658 and 11,808. This leaves 23,617 outer test rows. Remove every row of each canonical pair spanning roles (225 keys, 556 rows). Aggregate within roles. These adaptations change the published recipe's evaluation set.
- **Metz warm and all cold settings.** For each observed entity sort by SHA-256 of the UTF-8 string `pocket-v2-{axis}|20261203|{dataset}|{value}`, breaking ties by value. Dataset names are lowercase. For `cold-drug` use canonical SMILES, for `cold-target` the full sequence. For Metz `warm` use Python's string form of the tuple `(canonical_smiles, "s_" + sha256(sequence).hexdigest())`. Assign training through index `round(0.70 N) − 1` and validation up to but excluding `round(0.80 N)`, then test, with Python rounding. These cold assignments were created for this study.

## BindingDB document folds

Connect document identifiers co-occurring on each retained pair. Use the lexicographically smallest prefixed identifier (`doi:`, `pmid:`, `patent:`) of the connected component as its key. Hash the UTF-8 string `NEAR-document-v1|{key}` with SHA-256, interpret the full digest as a big-endian integer and reduce modulo five. For test fold `i`, validate on `(i + 1) mod 5` and train on the other three folds. Classify test pairs by observed training partners. Omit test rows involving a partner present in validation but absent from training.

| Fold | Train | Validation | Warm test | Cold-drug test | Cold-target test | Cold-both test | Omitted test |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12,611 | 4,021 | 62 | 2,593 | 44 | 1,348 | 188 |
| 1 | 13,175 | 3,671 | 77 | 2,861 | 58 | 733 | 292 |
| 2 | 13,919 | 3,277 | 63 | 2,311 | 183 | 1,034 | 80 |
| 3 | 11,927 | 5,663 | 66 | 1,906 | 30 | 1,134 | 141 |
| 4 | 10,969 | 4,235 | 191 | 4,328 | 59 | 866 | 219 |
| Pooled | — | — | 459 | 13,999 | 374 | 5,115 | 920 |

Each eligible pair enters the pooled test once (19,947 pairs). This is a retrospective document split of an inspected corpus.

## Transfer between Kd collections

Train and validate only on the source warm rows. Categorize destination queries using source training connectivity and exact sequences. No destination labels enter training or calibration.

| Source → destination | Source train | Source validation | Warm | Cold-drug | Cold-target | Cold-both |
|---|---:|---:|---:|---:|---:|---:|
| Davis → all BindingDB Kd pairs | 19,648 | 4,895 | 0 | 1,752 | 22 | 19,093 |
| BindingDB Kd → Davis warm test | 14,607 | 2,087 | 344 | 1,343 | 666 | 2,548 |

The BindingDB transfer source uses a separate warm split. Sort observed pairs by connectivity and sequence. Keep a maximum bipartite matching in training, then add the first observed edge of each remaining uncovered compound and target, in that order. The implementation uses sorted axes and SciPy `maximum_bipartite_matching` with `perm_type="column"`. With NumPy `default_rng(20261210)`, permute the remaining row indices. Set aside 4,173 test and 2,087 validation pairs in that order. The 4,173 internal test pairs are unused when predicting Davis. A zero in the table means no eligible query and no estimable score.

## Partition sensitivity only

This check reassigns roles within the development panels. It supplies neither independent validation nor a replacement for the original comparator evaluation. Index each axis from zero after sorting its full roster. The drug keys are canonical SMILES. Davis and Metz use target keys of the form `s_` followed by the lowercase SHA-256 hex digest of the sequence. KIBA uses the ordered keys of the full DeepDTA protein dictionary after lexicographic sorting, including unobserved P78527 at index 128. Only observed entities enter the allocation.

For warm, rank pairs from the original warm training pool. For each cold axis, rank only the corresponding original single-axis training IDs. Sort ascending by the SHA-256 digest of the UTF-8 string `NEAR-DTA/exposure-v1/20261218|{dataset}:{kind}|{index}`. Use lowercase panel names and `pair`, `drug` or `target` for the kind. Represent a pair as a Python tuple of integer indices, for example `(2, 41)`. With N equal to the size of the full observed population on that axis or the full observed pair set, assign the first `N − round(0.80 N)` eligible items to test and the next `round(0.80 N) − round(0.70 N)` to validation. Assign the rest of the full population to training, including the previously omitted KIBA warm keys. Apply the same cold-both and training-exposure filters as above.

| Panel | Setting | Train | Validation | Test | Omitted |
|---|---|---:|---:|---:|---:|
| Davis | Warm | 20,611 | 2,944 | 5,889 | 0 |
| Davis | Cold-drug | 20,784 | 2,598 | 6,062 | 0 |
| Davis | Cold-target | 20,604 | 2,924 | 5,916 | 0 |
| Davis | Cold-both | 14,544 | 258 | 1,218 | 13,424 |
| KIBA | Warm | 82,244 | 11,750 | 23,498 | 0 |
| KIBA | Cold-drug | 82,258 | 11,163 | 24,071 | 0 |
| KIBA | Cold-target | 79,184 | 12,175 | 26,133 | 0 |
| KIBA | Cold-both | 55,502 | 1,164 | 5,400 | 55,426 |
| Metz | Warm | 24,681 | 3,520 | 7,032 | 26 |
| Metz | Cold-drug | 24,682 | 3,538 | 7,039 | 0 |
| Metz | Cold-target | 24,786 | 3,189 | 7,238 | 46 |
| Metz | Cold-both | 17,347 | 322 | 1,448 | 16,142 |
