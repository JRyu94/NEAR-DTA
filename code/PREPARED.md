# Training and scoring with prepared panel inputs

The [reproduction guide](REPRODUCE.md) covers source verification, label preparation, regeneration and verification of the local matrices and precursor predictions and the four internal masking conditions. Its commands start at the repository root.

Run from the code directory with the packages in requirements-engine.txt. Each fit uses its own process on CPU. The optional output argument starts a fit. Without it the driver only checks the arrays.

~~~sh
python -B fit_prepared.py metz warm panel
python -B fit_prepared.py metz warm panel --seed 20261204 --arm intact --output fit.npz
python -B score.py fit.npz private_labels.npz
~~~

## Caller-supplied panel directory

Store arrays as ordinary NumPy NPZ without pickle. Use the original ordered identifiers, as identifier hashes determine validation groups. Keep labels for final evaluation in a separate file outside the fit directory. Verify source provenance and order independently. Shape checks cannot detect an incorrectly aligned feature or target-derived information in a structural input.

1. **features.npz** uses Unicode vectors drugs (canonical isomeric SMILES), targets (panel identifiers) and sequences (aligned to targets). Also provide finite floating point square matrices. Drug order applies to kd (the chemical similarity kernel), circular, pharmacophore, topology and extra_ligand. Target order applies to domain, pocket, geometry and extra_target.
2. **roles.npz** uses integer vectors train_d, train_t, valid_d, valid_t, test_d and test_t for zero-based drug and target indices. Include only train_y and valid_y as floating point response vectors, in the corresponding order and native study units. Use [partitions.py](PARTITIONS.md) to reconstruct the indices. Use original source precision, especially the native KIBA values. Test rows must satisfy the selected exposure pattern and remain disjoint from the rest.
3. **kiba.npz** is required only for KIBA. Provide valid and test as finite prediction vectors from the corresponding split-specific geometry predecessor, with valid_d, valid_t, test_d, test_t in matching order. Use a fit with no test outcomes. Warm and cold_drug also need gram, bits and morgan from cold_profile_study.fingerprints(drugs). The KIBA mixture uses the full validation response vector. The [precursor](KIBA_PRECURSOR.md) is trained once per outer setting and is not refitted within the internal masked folds. Its weight is removed and the remaining terms renormalized by fit_pocket_residual.projection. KIBA therefore has a different fitting history.
4. **private_labels.npz** is separate. Supply test_d, test_t and test_y only after finalizing predictions. The scorer checks ordered index identity, excludes measurement ties from concordance, awards half credit for prediction ties and uses the test mean for R². Score each seed separately before averaging metrics. Do not average fold CI or R² to recover pooled estimates.

## Constructing feature matrices

The Python API build_features.build(drugs, sequences, cores, coords, embeddings) returns an array dictionary for np.savez_compressed. The four maps use the same target keys. Preserve target order in sequences and add three reference entries named anchor:P00519, anchor:P24941 and anchor:P31749. Each entry needs the full sequence, a sorted vector of core residue indices (zero based), a normalized geometry descriptor and a residue-by-1280 array of frozen ESM-2 token values. For unmapped targets set both the core and descriptor to None to use the reference proxy. All three reference entries require observed cores and descriptors.

- engine/training_protein.py supplies the overlapping-window encoder and weight digest for facebook/esm2_t33_650M_UR50D. The caller provides the matching tokenizer and evaluation-mode model. The [source workflow](../protein/SOURCES.md) maps residues, checks aliases and produces the required tensors.
- engine/pocket_geometry_kernel.py builds the geometry descriptor from ordered alpha-carbon coordinates, amino-acid group IDs, region IDs (core 0, extension 1, shell 2) and confidence in [0,1]. Use TYPE_ID indexed by AA_ORDER. Verify all residues against the aligned sequence.
- engine/external_panel_features.py implements the Davis and Metz feature path. The KIBA branch uses the native anchor rows and original normalization order. Select `kiba=True` when calling the Python API for KIBA. For the study runs use the separate [2D chemistry environment](REPRODUCE.md#install-two-environments). engine/specificity_features.py supplies the extra context and chemical kernels.

## Training path

The driver fits the observed-panel component bank and a structural estimator. A calibration and confirmation rule selects the early blend. The occurrence, tail, axis and pocket stages then apply their own acceptance rules. The last step fits residual models from training-only held-out estimates and selects a correction on validation. Davis and Metz replay the preceding fits under the internal roles in engine/late.py. KIBA uses the native projection described above. The early residual, later joint-kernel correction and terminal forest are absent. The helper for spectral features in joint_kernel_completion.py remains a dependency of the final regression.

Supported panels are davis, kiba and metz. Use warm, cold_drug, cold_target or cold_both. The three seeds are 20261204, 20261205 and 20261206. The intact and five intervention options are intact, drug, target, joint, pocket and mean. An intervention replaces the neighborhood slot at every dependent call, then refits the mixture and selection steps. This portable driver recomputes model components rather than loading cached fold predictions. It has been smoke-tested on a synthetic warm panel. Agreement with historical benchmark checkpoints and all intervention paths requires a separate study-data run.

The output contains test indices, final prediction, B (baseline), Z (early blend), before_final, residual_choice, n_refit and fit identifiers. Use the optional --key argument in score.py to evaluate an intermediate vector. The source inventory in engine/sources.csv records SHA-256 of the study sources before extraction. The enclosing manifest hashes the delivered versions. Functions were extracted from the study scripts, retaining their numerical settings while removing scheduling, storage and cluster-specific operations. The portable interface adds input and ordering checks.
