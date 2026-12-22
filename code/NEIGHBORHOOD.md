# NEAR-DTA neighborhood component

This package implements the 112-feature neighborhood predictor and its five interventions for a supplied training panel. It uses NumPy and scikit-learn on CPU. No network, accelerator, model checkpoint or benchmark files are required for the example.

The output is **one component** of NEAR-DTA. Reported test scores also depend on the other component fits, validation-selected mixture, structural predictor and later refinements. Reproducing a full intervention requires applying the replacement at every affected outer and inner fit and refitting dependent steps. The module alone does not reproduce the end-to-end score tables.

## Run

Use the directory containing this file as the working directory. The checks used CPython 3.13.11, NumPy 2.3.5, scikit-learn 1.8.0, SciPy 1.17.1, joblib 1.5.3 and threadpoolctl 3.6.0. The last three also support scikit-learn. These version numbers describe the extraction checks. Historical environments may differ.

```sh
python -m unittest discover -s tests -p "test_neighborhood.py" -v
```

The eight tests use artificial inputs. One fits a small CPU regressor. The others check input integrity, episode masks, feature values, rank ties, query ordering across a chunk boundary, omission and reuse rules, and fallback behavior. Tests of the interventions record the estimator inputs without fitting an ensemble.

## Example

The synthetic query has an unseen drug and an unseen target. All three similarity matrices include the full roster. The response mask includes only the training cells.

```python
import numpy as np
from near_dta import features, fit_variants

d, t = np.indices((24, 20))
mask = (d < 23) & (t < 19) & ((d + 2 * t) % 5 != 0)
y = np.where(mask, 2 + .14*d - .1*t + .05*((d*t) % 7), np.nan)
kd = np.exp(-np.abs(np.subtract.outer(np.arange(24), np.arange(24))) / 7)
dist = np.abs(np.subtract.outer(np.arange(20), np.arange(20)))
kt = {"pocket": np.exp(-dist / 5), "domain": 1 - dist / 20}
idx = (np.array([23]), np.array([19]))
x = features(kd, kt, y, mask, idx)
assert x.shape == (1, 112)
results = fit_variants(kd, kt, y, mask, idx, "cold_both", seed=20261204)
print({name: vector[0] for name, vector in results.items()})
```

For just the intact predictor, call `fit_predict(kd, kt, y, mask, idx, kind, seed=20261204)`. Use `training_episodes(mask, kind)` to inspect the four training episodes without fitting.

## Inputs and outputs

* `kd` is a finite floating-point drug similarity matrix of shape (D, D). The variable name refers to the drug kernel. It does not denote dissociation constants.
* `kt["pocket"]` and `kt["domain"]` are finite floating-point target similarity matrices of shape (T, T). Supply similarities on their original scales. Larger values indicate closer neighbors.
* `y` is a floating-point response array of shape (D, T). A Boolean `mask` of that shape marks observed training cells. Require finite values on support. Fill remaining cells with NaN. Zero is a valid measured response if the mask is true.
* `idx` is a tuple of two equally long one-dimensional integer vectors of drug and target indices. Indices start at zero. Queries must be outside the mask. Predictions preserve input order. The caller determines how to separate training, validation and test records and supplies the correct exposure setting.
* `kind` is one of `warm`, `cold_drug`, `cold_target`, `cold_both`. It controls the masks used to create regression examples. It does not modify caller-supplied outer roles. Validation queries may be supplied together with test queries. Neither enters the support.
* Preserve roster order across all arrays. This order affects tie breaking, the reference indices and group assignment. The module does not build upstream similarities or check whether their construction used held-out labels.

## Feature map

Table 1 groups the 112 inputs to the boosted tree by source. The implementation stores the features in the column order below. The colors in the tree input of Fig. 1b indicate sources. The separate vector entering the weighted sum contains predictions.

| Source in Fig. 1b | Input color | Columns, inclusive | Count | Removal experiment |
| --- | --- | --- | ---: | --- |
| Statistics & anchors | Orange | 0–37 | 38 | Retained in Drug, Target and Joint |
| Same drug | Purple | 52–79 and 94–107 | 42 | Target |
| Same kinase | Blue | 38–51 and 80–93 | 28 | Drug |
| Joint neighbors | Green | 108–111 | 4 | Joint |

The source names refer to the partner held fixed. The Drug and Target experiments refer to the partner that varies. The five 14-column blocks are described in Supplementary Table S3 (Additional file 1, section S9).

Rows of `features` have dtype float32. Feature numbers start at zero. The intervention table uses half-open slices.

| Columns | Source |
| --- | --- |
| 0–2 inclusive | Drug log(1 + count), mean and population standard deviation |
| 3–5 inclusive | Corresponding target summaries |
| 6–21 inclusive | Similarities to 16 observed drug anchors |
| 22–37 inclusive | Pocket similarities to 16 observed target anchors |
| 38–51 inclusive | Other drugs on this target, drug similarity |
| 52–65 inclusive | Other targets for this drug, pocket similarity |
| 66–79 inclusive | Other targets for this drug, domain similarity |
| 80–93 inclusive | Other drugs, 0.6 profile + 0.4 drug similarity |
| 94–107 inclusive | Other targets, 0.6 profile + 0.4 pocket similarity |
| 108–111 inclusive | Joint weighted response mean, observed cell count, maximum masked similarity product and weighted response standard deviation |

The anchors use 16 evenly spaced integer positions in the sorted observed indices, allowing repeats. Each one-axis block stores similarities at ranks 1, 2, 4 and 8 followed by the corresponding responses. Missing ranks repeat the last available rank. Next come normalized weighted means and standard deviations for up to three and eight neighbors, the nearest neighbor’s log(1 + count) and the mean over all observations on that axis. Weights scale with exp(14 × similarity). An empty axis returns 14 NaNs. Profile similarity uses centered responses, adjusted cosine on shared measurements and shrinkage by m/(m + 6) for m shared partners.

The joint block selects up to 12 observed drugs and eight observed targets. Stable descending sorts break ties by roster order. For drug similarity u and pocket similarity v, the weight of an observed cell scales with exp(15 × (uv − 1)). Unobserved cells contribute zero weight and zero to the masked maximum. The original denominator floor is 10⁻¹⁵. With no joint observations, the four values are NaN, 0, 0 and NaN.

## Training and interventions

A NumPy generator seeded with 20261204 permutes all row indices, then all column indices, then the observed cells in row-major order. Each permutation modulo four assigns groups. The episode seed stays fixed when the estimator seed changes. Warm episodes hold out a cell group. Cold-drug and cold-target episodes hold out an entire row or column group, respectively. Cold-both episodes exclude the union of the row and column groups from support. Only observed cells in their intersection become regression examples. Cells with unequal row and column group numbers therefore do not become responses in the cold-both fit. Every episode needs nonempty support and the four episodes together need at least one response.

The estimator is scikit-learn’s histogram gradient boosting regressor, with 250 iterations, up to 31 leaves, minimum leaf size 30, learning rate 0.065, L2 penalty 2 and early stopping disabled. The registered estimator seeds are 20261204, 20261205 and 20261206. Each call limits native thread pools to one thread.

| Output key | Intervention |
| --- | --- |
| `intact` | Fit the original 112 columns. |
| `drug` | Omit columns [38, 52) and [80, 94), leaving 84. |
| `target` | Omit columns [52, 80) and [94, 108), leaving 70. |
| `joint` | Omit columns [108, 112), leaving 108. |
| `pocket` | Replace pocket similarity by domain similarity throughout this component, including anchors, hybrids and joint retrieval. |
| `mean` | Return column 108 from the original query matrix. Substitute the overall support response mean for missing values. |

When all omitted columns are NaN in both regression and query matrices, the intervention reuses a copy of the intact prediction. All three column omissions keep counts and anchor features. The Mean intervention replaces the full regression component. A difference between component outputs cannot by itself measure the effect on the final ensemble.

## Verification boundary

The four feature-building functions match the archived implementation at the Python syntax-tree level. On artificial panels, comparisons covered all four exposure settings, the three registered seeds and both float32 and float64 similarities. The archived and extracted routines produced the same regression matrices, labels, query matrices and estimator options for 96 estimator calls across 24 configurations. Recording estimators checked intervention dispatch, and weighted-mean predictions were compared directly. A separate single synthetic fit checked execution of the CPU estimator. These checks establish implementation agreement for the cases tested. They provide no evidence of predictive performance on new datasets.
