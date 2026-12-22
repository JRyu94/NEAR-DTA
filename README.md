# NEAR-DTA

**Predicting drug–target affinity from partially observed kinase panels**

NEAR-DTA estimates a missing response from measurements on related compounds and kinases.
A neighborhood tree uses 112 features computed from training observations, compound similarity
and protein features. The model combines those estimates with structural predictors.
Validation data determine which later corrections to apply.

This repository contains the Python implementation for the manuscript by **Donguk Ryu and Boreom Lee**. It includes the prepared-input training path, partition construction, five neighborhood interventions, scoring and the checks used for the paper. Section S11 of Additional file 1 identifies the software snapshot for the paper. The study data, manuscripts and third-party model weights are distributed separately or must be obtained from the original providers.

**Scope of reproduction.** You can test the implementation on synthetic data, reconstruct panel roles from the specified provider files and check published aggregates using Supplementary Information. Exact reproduction of the original fits also requires 31 study-specific numerical files, including precursor predictions. The authors retain these files pending redistribution clearance. Neither the public repository nor the supplement includes them. Original peer predictions and private grouped errors are also excluded.

## Try the model without study data

Use a fresh CPython 3.13 environment. Install the [training dependencies](code/requirements-engine.txt) and run these commands from the repository root. A CPU build of PyTorch is sufficient.

```sh
python -m pip install -r code/requirements-engine.txt
python -B protein/test_protein.py
cd code
python -B -m unittest discover -s tests -v
python -B smoke.py
cd ..
```

The smoke test creates a synthetic 40 × 40 panel in a temporary directory, fits the intact model and checks 250 predictions for shape and finiteness. It checks the software path only. The accuracy figures in the manuscript come from the study panels.

## Reconstruct study inputs

Use the [pinned input inventory](data/inputs/inputs.csv) and [source guide](data/inputs/DATA_SOURCES.md) to identify original files. The [reconstruction instructions](code/REPRODUCE.md) cover all three panels, the four exposure settings, the two masking decisions and the study-specific numerical inputs. The [Kd workflow](external/README.md) reconstructs the BindingDB cohort, linked-document folds and transfer roles from the verified archive and panel metadata. Access to raw data is subject to provider terms. Keep all nonpublic outputs outside the checkout.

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

The optional --masking flag selects pair, feature, error or both for the intact model. See the [masking experiment](code/REPRODUCE.md) before running these controls.

Use the [partition guide](code/PARTITIONS.md) to reconstruct the study indices from local provider files. The [neighborhood guide](code/NEIGHBORHOOD.md) explains how each intervention modifies the inputs. The [refinement guide](code/REFINEMENT.md) describes the validation decisions.
For KIBA, reproducing the reported fits also requires the original kernels and the split-specific predictions from the preceding geometry model. This repository does not regenerate those predictions.

## Verify the manuscript results

Run these checks inside the extracted S11 directory of Additional file 1, or copy its `data/` directory into this repository root. It contains aggregate results and input manifests. Only source manifests and acquisition notes are versioned in data/inputs. From the root, run

```sh
python -B check_tables.py data/results
python -B code/verify_results.py data --intervals
python -B code/verify_extra.py
```

The first command checks the comparison inventory for the twelve settings. The second verifies the data checksums and recomputes the grouped intervals for the feature interventions and partition sensitivity analysis. The third checks the external summaries and tie conventions.

For direct table or interval checks, supply the manuscript and S01/Evaluation.xlsx from Additional file 1 at the paths below. Use paths relative to S11 or adjust them for your checkout. The workbook check also requires openpyxl.

```sh
python -m pip install openpyxl==3.1.5
python -B check_tables.py data/results --docx NEAR-DTA_JCheminform.docx
python -B peer_check/check_intervals.py "../S01/Evaluation.xlsx"
```

The paper distinguishes 164 primary comparisons from 16 additional comparisons. The [paired error checker](peer_check/README.md) verifies the interval arithmetic for 160 primary comparisons with paired predictions. With authorized predictions or loss differences you can build the grouped inputs using [aggregate.py](peer_check/aggregate.py). The paper uses 36 families of paired bootstrap draws. The full replay needs the group sums or the original predictions.

## Scope and sources

- [Model code](code/README.md) maps the main operations to their entry points.
- [Protein kernels](protein/README.md) use prepared protein inputs. See the [ESM-2 checkpoint](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) and [AlphaFold DB](https://alphafold.ebi.ac.uk/) for upstream resources.
- [External roles](external/README.md) reconstruct document folds and transfer assignments from curated metadata. The original affinity records, third-party training pipelines and individual test predictions are outside this code repository.
- [SHA256SUMS](SHA256SUMS) records the files in this revision. [Usage and attribution](NOTICE.md) describes their status.

## License

[MIT](LICENSE) for the authors’ own software. See [NOTICE.md](NOTICE.md) for the scope and exclusions.
