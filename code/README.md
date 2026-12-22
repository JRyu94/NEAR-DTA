# Model code

The [repository guide](../README.md) gives a CPU test and the full list of required inputs.

| Step | Code and documentation |
|---|---|
| Reconstruct splits | [partitions.py](partitions.py) and the [source requirements](PARTITIONS.md) |
| Build kernel inputs | [build_features.py](build_features.py) and [protein features](../protein/README.md) |
| Compute the 112 training-panel features | [near_dta/neighborhood.py](near_dta/neighborhood.py) and [five interventions](NEIGHBORHOOD.md) |
| Fit the ensemble and apply validation rules | [fit_prepared.py](fit_prepared.py), [array schema](PREPARED.md) and [refinement](REFINEMENT.md) |
| Evaluate final predictions | [score.py](score.py) checks the order of test indices before computing the four metrics |
| Check published estimates | [verify_results.py](verify_results.py) and [verify_extra.py](verify_extra.py) use the supplementary aggregate files |

Use requirements-engine.txt for the prepared-input CPU path. The separate requirements.txt
records the environment used for earlier component checks. Install them in separate environments
if reproducing both sets of software versions. The source inventory in engine/sources.csv records
the study scripts before extraction. The repository manifest records the actual distributed files.
