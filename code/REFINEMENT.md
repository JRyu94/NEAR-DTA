# NEAR-DTA prediction mixing and validation rules

This module implements the fixed R26 prediction mixer, structural selection, and late residual fitting and selection. It operates on caller-supplied arrays. Reproducing full benchmark predictions additionally requires the original data splits, fitted component scores, kernels, training-only held-out predictions, and the intermediate score-range, axis and pocket stages. The [prepared-input driver](PREPARED.md) recomputes the intermediate fits from supplied feature matrices and other panel-specific inputs.

```python
from near_dta.refinement import (
    fit_base, select_structural, predict_corrections, select_late
)
```

## Row contract

Use finite, one-dimensional NumPy prediction arrays in a common order with validation rows first and query rows last. Supply only validation responses as `truth`. The list `valid` contains one ordered pair of original string identifiers per validation response, with compound first. Strings determine the hash partitions. Renaming an identifier can change a partition. The modes are `warm`, `cold_drug`, `cold_target`, and `cold_both`. Each selector returns predictions for all rows and a decision record. No query labels enter selection.

## Base and structural blend

1. Call `fit_base(values, truth, valid, mode)` with a dictionary of component prediction arrays in their original order. For a prediction matrix X and responses y, weights w are nonnegative and sum to one. The objective is `mean(e² + 0.30 sqrt(e² + 0.02²)) + 0.0005 wᵀw`, where `e = (X − y[:, None]) w`. SLSQP starts at equal weights, uses an analytic gradient, a tolerance of 1e-11, and at most 400 iterations. A failed optimization raises an error. Successful weights are clipped and normalized.
2. Davis and Metz use the early calibration rows. The early partition groups validation rows by compound for warm and cold-drug, and by target for cold-target. Cold-both uses opposite diagonal blocks of the compound and target halves. The two mixed blocks are omitted from calibration and confirmation.
3. For KIBA pass the transfer-adjusted predecessor separately as `kiba_predecessor` and supply the remaining components including geometry in `values`. The function appends the predecessor and fits on **all validation rows**. It searches fractions from 1 to 0 in 0.01 steps, taking the largest move from the predecessor toward the fitted mixture that preserves both validation MSE and MAE within 1e-12. The subsequent confirmation rows were therefore also used in mixing.
4. Call `select_structural(previous, structure, truth, valid, mode)` on the resulting baseline B and supplied structural prediction P. On early calibration rows compute `d = P − B` and `α = clip(dᵀ(y − B) / (dᵀd), 0, 1)`. A zero denominator gives zero. Apply `B + αd` only if both confirmation MSE and MAE decrease strictly. Otherwise retain B.

## Late residuals

The late baseline s must include the intervening refinements. Using the early blend in its place changes the experiment. Callers must construct training-only held-out baseline scores without using the response of each fitted row.

```python
candidates = predict_corrections(
    fit_indices, fit_y, fit_previous, query_indices, query_previous, kd, kt,
    seed=20261204,
)
final, report = select_late(query_previous, candidates, truth, valid, mode)
```

- Both index matrices contain zero-based integer pairs aligned to the compound and target Gram matrices. Supply a chemical matrix as `kd` and a single pocket matrix as `kt`. Both must be finite and symmetric with positive diagonals. The query matrix includes validation rows first. Use seed 20261204, 20261205, or 20261206.
- The fit target is `fit_y − fit_previous`. The additive Ridge design includes a constant, a clipped standardized score, three hinges, scaled identity indicators, and centered Nyström features of rank at most 16 with up to 256 landmarks per axis. The conditional design adds score interactions and products of up to eight features per axis. Both use penalty 8, no separate intercept and LSQR. The return values are complete predictions `s + r`. An empty fit set returns the preceding scores for both candidates.
- Late calibration hashes pairs in warm and groups withheld entities in the cold settings with its own hash rule. Cold-both again uses opposite diagonal blocks. The common multiplier is `β = clip(Σₖ rₖᵀ(y − s) / Σₖ rₖᵀrₖ, 0, 1)` on calibration rows across the two candidates. A zero denominator gives zero.
- The smallest calibration MSE wins, with ties resolved in order of previous, additive, conditional. Accept this choice only if confirmation MSE decreases strictly and MAE does not increase. Otherwise retain s without trying another arm. The legacy field `report["alpha"]` stores the proposed shared multiplier. The applied value `report["beta"]` is zero when the previous prediction is retained.

## Checks

From the code directory run `python -m unittest discover -s tests -p "test_refinement.py" -v`. The tests use synthetic inputs and the dependencies listed in NEIGHBORHOOD.md.

An internal comparison against the research implementation matched 24 standard mixtures, 26 KIBA safeguard cases, 24 structural decisions, 24 late decisions and 12 Ridge prediction arrays on synthetic inputs. These checks cover the extracted calculations only. They do not establish reproduction of the complete workflow or benchmark scores.
