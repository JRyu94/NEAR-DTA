# Rebuild NEAR-DTA from public sources

Use this workflow for the original Davis, KIBA and Metz settings. Run commands from the repository root. Use a new work directory outside the repository. Every intermediate array is created locally. No download of an author-generated model, prediction vector or similarity matrix is required.

## Install two environments

The 2D kernels depend on the original RDKit version. The study's roster and KIBA conformers use a different version. Keep the two Python environments separate. The protein requirements include the main engine dependencies.

**Windows PowerShell**

```powershell
py -3.13 -m venv ../engine
py -3.12 -m venv ../ligands
$main = "../engine/Scripts/python.exe"
$chem = "../ligands/Scripts/python.exe"
& $main -m pip install -r protein/requirements-protein.txt
& $chem -m pip install -r code/requirements-ligands.txt
& $main -B code/fetch_inputs.py ../work panels
& $main -B code/fetch_inputs.py ../work structures
& $main -B code/fetch_inputs.py ../work esm
& $main -B code/run_panel.py ../work davis --ligand-python $chem
```

**Linux**

```sh
python3.13 -m venv ../engine
python3.12 -m venv ../ligands
. ../engine/bin/activate
python -m pip install -r protein/requirements-protein.txt
../ligands/bin/python -m pip install -r code/requirements-ligands.txt
python -B code/fetch_inputs.py ../work panels
python -B code/fetch_inputs.py ../work structures
python -B code/fetch_inputs.py ../work esm
python -B code/run_panel.py ../work davis --ligand-python ../ligands/bin/python
```

Review the [panel sources](../data/inputs/DATA_SOURCES.md) and [structure and weight sources](../protein/SOURCES.md) under their provider terms before fetching. The downloads include 11 panel files, 1ATP, 277 AlphaFold DB models and five ESM files including a 2.61 GB checkpoint. Add `--panel davis`, `--panel kiba` or `--panel metz` to the panels and structures commands if only one dataset is needed. Each panel uses three reference sequences from the KIBA dictionary. A fetch verifies local files and skips completed downloads. If a digest fails, check the provider version. The downloader leaves existing files untouched.

## Run the study

The runner prints the plan unless you add `--execute`. The commands below show the complete runs, including fitting and scoring. On Windows substitute `& $main` for `python` and `$chem` for `../ligands/bin/python`. The main environment runs every step except the five 2D kernels.

```sh
python -B code/run_panel.py ../work davis --ligand-python ../ligands/bin/python --execute
python -B code/run_panel.py ../work kiba  --ligand-python ../ligands/bin/python --execute
python -B code/run_panel.py ../work metz  --ligand-python ../ligands/bin/python --execute
```

Each command runs warm, cold-drug, cold-target and cold-both. A full study has 36 intact NEAR-DTA fits. KIBA first trains a separate 200-epoch model in each setting. CPU is the default. With a compatible PyTorch installation, `--device cuda` uses the visible CUDA device for frozen ESM inference and KIBA precursor training. Final NEAR-DTA estimation runs on CPU. Use a machine with space for the prepared tensors and multiple GB of free RAM. Training all four KIBA precursors on CPU can take substantial time.

To run selected stages, repeat `--stage`. Stages run in the order below. The runner stops if any command fails. It prints each standalone command so you can run an individual step later. Start from the first missing step and use fresh destinations for unfinished outputs. Do not repeat the whole workflow in a populated work directory.

| Stage | Program | Local output under the work directory |
|---|---|---|
| `prepare` | [prepare_panel.py](prepare_panel.py) | `prepared/PANEL/` with a roster, per-setting role archives and separate evaluation labels |
| `ligands` | [ligand_rebuild.py](ligand_rebuild.py) | Five exact-checked 2D matrices in `cache/PANEL/` using the ligand environment |
| `proteins` | [prepare_sources.py](../protein/prepare_sources.py), [protein_rebuild.py](protein_rebuild.py) | Residue records in `proteins/PANEL/` and four matrices in `cache/PANEL/` |
| `precursor` | [kiba_precursor.py](kiba_precursor.py), KIBA only | Local conformers and one pair of prediction vectors per setting in `cache/kiba/` |
| `assemble` | [assemble_study.py](assemble_study.py) with `--rebuilt` | Per-setting feature files and `prepared/PANEL/assembly.json` |
| `check` | [fit_prepared.py](fit_prepared.py) without an output | Checks input types, role order and exposure without fitting |
| `fit` | [fit_prepared.py](fit_prepared.py) | One file per setting and seed in `fits/PANEL/` |
| `score` | [score.py](score.py) | Per-fit JSON on standard output with n, MSE, MAE, CI and R² |

For example, these commands stop before the expensive KIBA fitting step. Use this option instead of the complete KIBA command above.

```sh
python -B code/run_panel.py ../work kiba --stage prepare --stage ligands --stage proteins --ligand-python ../ligands/bin/python --execute
python -B code/kiba_precursor_test.py
```

Continue with the following commands after checking the inputs. The [precursor guide](KIBA_PRECURSOR.md) covers one-setting runs and recovery after interruption.

```sh
python -B code/run_panel.py ../work kiba --stage precursor --execute
python -B code/run_panel.py ../work kiba --stage assemble --stage check --execute
python -B code/run_panel.py ../work kiba --stage fit --stage score --execute
```

## From source rows to matching panels

Each call to `prepare_panel.py` checks the provider files and the combined digest of both historical partitions. It writes the ordered `roster.npz`, four `SETTING/roles.npz` files for fitting, four separate `evaluation/SETTING.npz` files for scoring, and a provenance record. The test indices are needed for prediction. The test responses are excluded from each fitting archive. Do not provide the evaluation directory to a trainer. The optional `--cohort sensitivity` rebuilds the alternative role assignments only. The structural predictions below are tied to the original cohort.

- Davis requires the [partition inputs](PARTITIONS.md), `davis_Y` and `davis_ligands_can`. The reader accepts only the pinned matrix digest and reads its numeric payload without unpickling. It checks compound indices and each transformed value against the retained pair table with absolute tolerance 2e-7. A 10,000 nM entry scores 5 under this convention.
- KIBA uses the released score and an arithmetic mean for each retained canonical pair. Duplicate keys crossing roles are omitted from the original warm split. The roster includes a 229th, unmeasured sequence entry and 228 observed targets.
- Metz uses numeric pKi values from the released table. The reader checks the distribution digest. It does not redo the manual reconciliation with the primary workbook.

The study check matched ordered roles and train/validation values across the twelve original conditions. Matching the inputs does not establish convergence or equality of model scores across machines.

## Assemble the reference feature matrices

The default reconstruction workflow calls `assemble_study.py PANEL ../work/prepared/PANEL ../work/cache/PANEL --rebuilt`. Replace `PANEL` with the lowercase panel name. It reads no evaluation labels. It checks the original roster, responses for fitting and ordered roles against [reference digests](study_io.py).

* **Chemical inputs.** Each panel has `kd`, `circular`, `pharmacophore`, `topology` and `extra_ligand`. All five matrices must match the reference digests. For KIBA, the main environment separately builds and checks the additional chemical fingerprints used in warm and cold-drug.
* **Protein inputs.** Each panel has `domain`, `pocket`, `geometry` and `extra_target`. The producer checks the ordered roster and the local protein input hashes. The assembly step checks every matrix against its generation record.
* **KIBA predictions.** The four files `warm.npz`, `cold_drug.npz`, `cold_target.npz` and `cold_both.npz` contain only two prediction vectors each. Their receipts bind them to their own roles, protein manifest, roster and prediction hashes. Test outcomes are reserved for the scorer.

The field `differs_from_reference` in `assembly.json` lists any input arrays with different historical content hashes. A newly trained model or a change of ESM device can change the numerical results. An empty list establishes input identity only. For a strict archival check with authorized historical arrays, omit `--rebuilt` and supply the original local cache. That separate mode refuses any numerical mismatch. Both modes preserve the original train, validation and test roles.

## Verification scope

The source checks covered all 12 role assignments and all 15 newly computed ligand matrix digests. The pocket reconstruction matched the recorded counts in each region for all 277 mapped source structures. On three reference proteins and one proxy, fresh CPU ESM embeddings yielded KIBA protein submatrices with a maximum absolute difference below 2.5 × 10⁻⁸ from the archived values. This small check does not cover the full protein roster.

The synthetic KIBA test runs two epochs and checks validation selection, output ordering and data separation. The 12 input checks used newly generated ligand matrices with archived protein matrices and KIBA prediction vectors. Neither test certifies a complete rerun of the historical fits. Compare newly generated metrics with the paper only after recording the input digests, device and software versions.

## Fit the model and the four masking conditions

Use a separate process and output name for each command. Run the default `both` model once per panel, setting and seed. For the cold settings only, also run the other three policies. For instance, these commands compare masks on the same KIBA cold-drug split with the first seed.

```sh
python -B code/fit_prepared.py kiba cold_drug ../work/prepared/kiba/cold_drug --masking both --output ../work/both.npz
python -B code/fit_prepared.py kiba cold_drug ../work/prepared/kiba/cold_drug --masking feature --output ../work/feature.npz
python -B code/fit_prepared.py kiba cold_drug ../work/prepared/kiba/cold_drug --masking error --output ../work/error.npz
python -B code/fit_prepared.py kiba cold_drug ../work/prepared/kiba/cold_drug --masking pair --output ../work/pair.npz
python -B code/score.py ../work/both.npz ../work/prepared/kiba/evaluation/cold_drug.npz
```

| Masking option | Neighborhood features | Held-out errors |
|---|---|---|
| pair | Pair shuffle | Pair shuffle |
| feature | Match exposure | Pair shuffle |
| error | Pair shuffle | Match exposure |
| both | Match exposure | Match exposure |

A shuffle preserves the original withheld pool and episode sizes. One permutation maps eligible training cells among themselves and another maps the remaining training cells. All episodes at that stage use the same bijection. A pair never enters its own support. The random number generator uses 18012026 for neighborhood features and 18022026 for the held-out errors. Davis and Metz permute the fitting, calibration, held and omitted indices together. KIBA permutes the component cross-fitting episodes. Outer validation and test assignments remain fixed.

The four settings are `warm`, `cold_drug`, `cold_target` and `cold_both`. Use `--seed` with 20261204, 20261205 and 20261206, score each seed separately, then average the metrics. Warm already holds out pairs and shares one prediction per seed. The masking comparison uses the intact tree, separately from the [five neighborhood interventions](NEIGHBORHOOD.md). Only the original exposure-matched setting supports those interventions.
