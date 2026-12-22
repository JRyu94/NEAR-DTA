# Reconstruct the study inputs and the internal masking controls

Use Python 3.13 with [requirements-engine.txt](requirements-engine.txt) from the repository root. Keep restricted sources and all generated arrays in private directories outside the source checkout. In the examples, replace `sources`, `prepared` and `cache` with those locations. The commands run locally without downloading data.

## From source rows to matching panels

Obtain the releases listed by the study input manifest under the respective provider terms. Preserve each relative path. Supply the manifest from the supplementary material with `--manifest path/to/inputs.csv` if absent from `data/inputs`.

```sh
python -B code/prepare_panel.py davis sources prepared/davis
python -B code/prepare_panel.py kiba sources prepared/kiba
python -B code/prepare_panel.py metz sources prepared/metz
```

Each command checks the provider files and the combined digest of both historical partitions. It writes the ordered `roster.npz`, four `SETTING/roles.npz` files for fitting, four separate `evaluation/SETTING.npz` files for scoring, and a provenance record. The test indices are needed for prediction. The test responses are excluded from each fitting archive. Do not provide the evaluation directory to a trainer. The optional `--cohort sensitivity` rebuilds the alternative role assignments only. The structural predictions below are tied to the original cohort.

- Davis requires the [partition inputs](PARTITIONS.md), `davis_Y` and `davis_ligands_can`. The reader accepts only the pinned matrix digest and reads its numeric payload without unpickling. It checks compound indices and each transformed value against the retained pair table with absolute tolerance 2e-7. A 10,000 nM entry scores 5 under this convention.
- KIBA uses the released score and an arithmetic mean for each retained canonical pair. Duplicate keys crossing roles are omitted from the original warm split. The roster includes a 229th, unmeasured sequence entry and 228 observed targets.
- Metz uses numeric pKi values from the released table. The reader checks the distribution digest. It does not redo the manual reconciliation with the primary workbook.

The study check matched ordered roles and train/validation values across the twelve original conditions. Matching the inputs does not establish convergence or equality of model scores across machines.

## Assemble the reference feature matrices

The following commands require the study-derived numeric artifacts in addition to the provider files. The 31 study-derived matrices and precursor vectors are retained by the authors pending redistribution clearance. They are not included in the public repository or the supplementary archive. The reconstruction commands below require separate, authorized access to these numeric files. [assemble_study.py](assemble_study.py) verifies the ordered roster, each setting's fitting roles and responses, the numeric kernels and KIBA precursor predictions against content digests. It does not read the evaluation archives. On a data mismatch, check versions, row order and scope rather than bypassing the checks.

```sh
python -B code/assemble_study.py davis prepared/davis cache/davis
python -B code/assemble_study.py kiba prepared/kiba cache/kiba
python -B code/assemble_study.py metz prepared/metz cache/metz
```

Each panel requires nine NPZ files, named by field, with a single matching array in each. The fields are `kd`, `circular`, `pharmacophore`, `topology`, `extra_ligand`, `domain`, `pocket`, `geometry` and `extra_target`. KIBA also requires `warm.npz`, `cold_drug.npz`, `cold_target.npz` and `cold_both.npz`. They contain only the two precursor prediction vectors `valid` and `test` in the respective role orders. They are predictions of a supervised geometry model, not observed affinity values. The program regenerates KIBA molecular fingerprints and their two similarity matrices from the ordered drug roster and checks them against the archived digest. It then writes the [prepared arrays](PREPARED.md) in each setting directory. Use fresh output directories to avoid mixing versions.

The code in [build_features.py](build_features.py) supports alternative preprocessing from aligned cores, coordinates and ESM inputs. Some regenerated ligand kernels differed from historical arrays in a cross-environment check. Use the pinned matrices for exact comparisons. Structure mapping and separate training of the KIBA geometry predecessor are upstream steps. Digest verification cannot replace those inputs or prove how their upstream models were trained.

## Fit the model and the four masking conditions

Use a separate process and output name for each command. Run the default `both` model once per panel, setting and seed. For the cold settings only, also run the other three policies. For instance, these commands compare masks on the same KIBA cold-drug split with the first seed.

```sh
python -B code/fit_prepared.py kiba cold_drug prepared/kiba/cold_drug --masking both --output both.npz
python -B code/fit_prepared.py kiba cold_drug prepared/kiba/cold_drug --masking feature --output feature.npz
python -B code/fit_prepared.py kiba cold_drug prepared/kiba/cold_drug --masking error --output error.npz
python -B code/fit_prepared.py kiba cold_drug prepared/kiba/cold_drug --masking pair --output pair.npz
python -B code/score.py both.npz prepared/kiba/evaluation/cold_drug.npz
```

| Masking option | Neighborhood features | Held-out errors |
|---|---|---|
| pair | Pair shuffle | Pair shuffle |
| feature | Match exposure | Pair shuffle |
| error | Pair shuffle | Match exposure |
| both | Match exposure | Match exposure |

A shuffle preserves the original withheld pool and episode sizes. One permutation maps eligible training cells among themselves and another maps the remaining training cells. All episodes at that stage use the same bijection. A pair never enters its own support. The random number generator uses 18012026 for neighborhood features and 18022026 for the held-out errors. Davis and Metz permute the fitting, calibration, held and omitted indices together. KIBA permutes the component cross-fitting episodes. Outer validation and test assignments remain fixed.

The four settings are `warm`, `cold_drug`, `cold_target` and `cold_both`. Use `--seed` with 20261204, 20261205 and 20261206, score each seed separately, then average the metrics. Warm already holds out pairs and shares one prediction per seed. The masking comparison uses the intact tree, separately from the [five neighborhood interventions](NEIGHBORHOOD.md). Only the original exposure-matched setting supports those interventions.

## Preparing an artifact for distribution

This step is for owners of the original analysis files. Pass `--from-archive ARCHIVE` to the assembly command with a **new** cache directory. The importer expects these local source names under ARCHIVE.

- For Davis and Metz, supply `panel.npz` with the seven base kernels and both ordered axes, and `extra.npz` with the two additional kernels under `ligand` and `target`.
- For KIBA, supply `drug.npz` (kernel), `target.npz` (domain and pocket), `ligand.npz` (circular, pharmacophore and topology), `geometry.npz` (geometry), `extra.npz`, and per-setting `SETTING_valid.npz` and `SETTING_test.npz` with drug, target and prediction vectors.

The importer selects only the numerical matrices and precursor predictions after checking their identities. Only those 31 numeric files are candidates for a separate data deposit. The prepared training directories contain source identities and affinity records and must remain separate. A matrix of molecular similarities may still enable linkage. Check the rights and terms for each source before publishing any derived material. If permitted, preserve a versioned deposit, link it from the paper, and test a clean checkout against its contents.
