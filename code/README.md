# Model code

The [repository guide](../README.md) gives a CPU test and the full list of required inputs.

| Step | Code and documentation |
|---|---|
| Run one or more stages | [Local runner](run_panel.py) and [environment setup](REPRODUCE.md) |
| Verify and download source inputs | [fetch_inputs.py](fetch_inputs.py) |
| Reconstruct splits | [partitions.py](partitions.py) and the [source requirements](PARTITIONS.md) |
| Prepare training responses, separate evaluation files and reference kernels | [Reproduction guide](REPRODUCE.md), [prepare_panel.py](prepare_panel.py) and [assemble_study.py](assemble_study.py) |
| Compare the two internal exposure masks | [Masking experiment](REPRODUCE.md#fit-the-model-and-the-four-masking-conditions) and [permutations](near_dta/masking.py) |
| Rebuild chemical and protein kernels | [Ligand producer](ligand_rebuild.py), [protein preparation](../protein/SOURCES.md), [protein producer](protein_rebuild.py) |
| Train the KIBA precursor | [Geometry inputs and training](KIBA_PRECURSOR.md) |
| Compute the 112 training-panel features | [near_dta/neighborhood.py](near_dta/neighborhood.py) and [five interventions](NEIGHBORHOOD.md) |
| Fit the ensemble and apply validation rules | [fit_prepared.py](fit_prepared.py), [array schema](PREPARED.md) and [refinement](REFINEMENT.md) |
| Evaluate final predictions | [score.py](score.py) checks the order of test indices before computing the four metrics |
| Check published estimates | [verify_results.py](verify_results.py) and [verify_extra.py](verify_extra.py) require separate aggregate exports |

Use requirements-engine.txt for the prepared-input CPU path. The separate requirements.txt
records the environment used for earlier component checks. Install them in separate environments
if reproducing both sets of software versions. The source inventory in engine/sources.csv records
the study scripts before extraction. The repository manifest records the actual distributed files.
