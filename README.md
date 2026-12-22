# NEAR-DTA

**Predicting drug–target affinity from partially observed kinase panels**

NEAR-DTA estimates a missing response from measurements on related compounds and kinases.
A neighborhood tree uses 112 features computed from training observations, compound similarity
and protein features. The model combines those estimates with structural predictors.
Validation data determine which later corrections to apply.

**Donguk Ryu and Boreom Lee**

This repository includes the panel preparation, training and evaluation code for Davis, KIBA and Metz. It covers warm, cold-drug, cold-target and cold-both prediction. The [reproduction guide](code/REPRODUCE.md) starts from public source files and a fresh local working directory.

## What can be rebuilt?

| Step | Public code | Output stored locally |
|---|---|---|
| Retrieve and check inputs | [Downloader](code/fetch_inputs.py), [panel inventory](data/inputs/inputs.csv), [structure inventory](protein/structures.csv) | Source files, 1ATP, AlphaFold DB structures and frozen ESM-2 weights |
| Assign training, validation and test roles | [Panel preparation](code/prepare_panel.py) | Ordered entities, four settings per panel and separate evaluation labels |
| Compute chemical similarity | [Ligand kernels](code/ligand_rebuild.py) | Five matrices per panel |
| Map pockets and encode proteins | [Structure preparation](protein/SOURCES.md), [protein kernels](code/protein_rebuild.py) | Four matrices per panel |
| Train the KIBA geometry model | [Conformers](code/prepare_conformers.py), [precursor training](code/KIBA_PRECURSOR.md) | Four files of ordered validation and test predictions |
| Fit and evaluate NEAR-DTA | [Assembly](code/assemble_study.py), [estimator](code/fit_prepared.py), [scoring](code/score.py) | Predictions, MSE, MAE, concordance index and R² |

The 27 matrices and four KIBA prediction files are generated locally. The repository contains no study arrays, fitted weights or individual predictions. The original numerical artifacts stay private. New ESM representations and trained predictions can vary across systems. Each panel's `assembly.json` records differences from the historical content hashes. The checks in this repository do not establish that a fresh training run will recover every published score.

## Try the model without study data

Use a fresh CPython 3.13 environment. Install the [training dependencies](code/requirements-engine.txt) and run these commands from the repository root. A CPU build of PyTorch is sufficient.

```sh
python -m pip install -r code/requirements-engine.txt
python -B protein/test_protein.py
python -B protein/test_sources.py
python -B code/kiba_precursor_test.py
python -B code/ligand_test.py
cd code
python -B -m unittest discover -s tests -v
python -B smoke.py
cd ..
```

The smoke test creates a synthetic 40 × 40 panel in a temporary directory, fits the intact model and checks 250 predictions for shape and finiteness. It checks the software path only. The accuracy figures in the manuscript come from the study panels.

## Run from public inputs

Use two isolated environments. The original 2D kernels used RDKit 2024.03.5. Roster construction and the KIBA conformers use RDKit 2025.09.6. The [setup guide](code/REPRODUCE.md#install-two-environments) includes Windows and Linux instructions.

After installation, use the main Python 3.13 environment for the commands below. Replace `../ligands/bin/python` with the Python 3.12 executable from the ligand environment. Check each provider's terms before downloading. Keep the working directory outside the checkout.

```sh
python -B code/fetch_inputs.py ../work panels
python -B code/fetch_inputs.py ../work structures
python -B code/fetch_inputs.py ../work esm
python -B code/run_panel.py ../work davis --ligand-python ../ligands/bin/python
python -B code/run_panel.py ../work kiba  --ligand-python ../ligands/bin/python
python -B code/run_panel.py ../work metz  --ligand-python ../ligands/bin/python
```

The first three commands download verified inputs. The last three **print** the plan. Append `--execute` to a panel command to run it. Each full panel run fits the intact model under four settings and three seeds. KIBA also runs four separate 200-epoch precursor fits. See [stage selection and resource use](code/REPRODUCE.md#run-the-study) before launching.

## Train and score on prepared inputs

Read the [array schema and training procedure](code/PREPARED.md) before fitting. A panel directory contains feature matrices and ordered train, validation and test indices. Keep the test labels in a separate file. The following example assumes that `panel/` and `private_labels.npz` are available in the working directory.

```sh
python -B code/fit_prepared.py metz warm panel
python -B code/fit_prepared.py metz warm panel --arm intact --seed 20261204 --output fit.npz
python -B code/score.py fit.npz private_labels.npz
```

The first command checks the inputs. The second writes a new prediction file. The scorer checks the test indices and computes MSE, MAE, concordance index and R².

| Argument | Choices |
|---|---|
| Panel | `davis`, `kiba`, `metz` |
| Test setting | `warm`, `cold_drug`, `cold_target`, `cold_both` |
| Model or intervention | `intact`, `drug`, `target`, `joint`, `pocket`, `mean` |

The optional `--masking` flag selects pair, feature, error or both for the intact model. See the [masking experiment](code/REPRODUCE.md) before running these controls.

Use the [partition guide](code/PARTITIONS.md) to reconstruct the study indices from local provider files. The [neighborhood guide](code/NEIGHBORHOOD.md) explains how each intervention modifies the inputs. The [refinement guide](code/REFINEMENT.md) describes the validation decisions.

## Scope of result checks

Use [score.py](code/score.py) for predictions generated by this workflow. The historical comparison and interval checkers in [check_tables.py](check_tables.py), [verify_results.py](code/verify_results.py), [verify_extra.py](code/verify_extra.py) and [peer_check](peer_check/README.md) require separate analysis exports. A formatted supplement alone cannot supply their machine-readable inputs. The checkers do not retrain third-party comparators.

The [BindingDB Kd workflow](external/README.md) reconstructs cohort selection, linked-document folds and transfer roles. It is separate from the three-panel training workflow.

## Further reading

- [Model code](code/README.md) maps the main operations to their entry points.
- [Protein kernels](protein/README.md) use locally prepared protein inputs. See the [ESM-2 checkpoint](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) and [AlphaFold DB](https://alphafold.ebi.ac.uk/) for upstream resources.
- [External roles](external/README.md) reconstruct document folds and transfer assignments from curated metadata. The original affinity records, third-party training pipelines and individual test predictions are outside this code repository.
- [SHA256SUMS](SHA256SUMS) records the files in this revision. [Usage and attribution](NOTICE.md) describes their status.

## License

[MIT](LICENSE) for the authors’ own software. See [NOTICE.md](NOTICE.md) for the scope and exclusions.
