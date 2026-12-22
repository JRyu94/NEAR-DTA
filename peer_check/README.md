# NEAR-DTA paired error interval checks

The checker reads the three Peer worksheets in S01/Evaluation.xlsx of Additional file 1. It compares the fixed NEAR-DTA results with eligible original comparators across Davis, KIBA and Metz. The four test settings in each panel are warm, cold-drug, cold-target and cold-both.

## Workbook check

Use Python 3.12.16 with NumPy 2.3.5 and openpyxl 3.1.5. From this directory, inside the extracted S11 directory, run

~~~sh
python -B check_intervals.py "../../S01/Evaluation.xlsx"
~~~

The workbook alone supports a check of the comparison inventory, paired mean differences, adjusted interval arithmetic and signs in the leader summary. This mode does not regenerate the sampling distribution. The JSON reports whether resampling was performed.

## Recompute from authorized grouped errors

The author-side run used grouped error sums. These inputs are excluded from this folder because some groups contain one observation. The verification.json record in section S11 documents the full replay against the S01 workbook. Access to the underlying grouped errors or independently regenerated equivalents is required to repeat the Monte Carlo step.

~~~sh
python -B check_intervals.py "../../S01/Evaluation.xlsx" --group-sums group_sums.npz --receipt my_check.json
~~~

The checker also accepts an archive with a root-level group_sums.npz. It reads only that member. No training, prediction or model selection is performed.

### Input format

The numeric NPZ contains 36 double-precision matrices named x0_0 through x11_2. The first index follows the panel order above, then the four test settings within each panel. The second index selects connectivity, scaffold or protein sequence grouping in that order. Rows follow the sorted unique group identifiers used in each analysis. Row order matters for a fixed random stream.

Column one contains the count of pairs in each group. Subsequent columns alternate sums of squared-error and absolute-error differences for comparators sorted by the exact method names in Peer errors, retaining only rows labelled Paired. For each pair and metric, average the NEAR-DTA loss over seeds, then subtract the corresponding comparator loss. Sum these differences over pairs in a group. Do not take the loss of a seed-averaged prediction.

The replay draws groups with replacement 100,000 times per matrix, using NumPy SeedSequence with the values 20261220 and the two matrix indices. All columns share each draw. Dividing by the resampled number of observations gives each error contrast. Pointwise intervals use the 2.5th and 97.5th percentiles. For simultaneous limits, the algorithm first scales each centered contrast by its own bootstrap standard deviation. Within each family it uses the 1 − 0.05/36 quantile of the per-draw absolute maximum across scaled contrasts. The checker compares the effect, both sets of limits, standard error and critical value against the worksheet. Absolute tolerance is 2 × 10⁻¹⁰ and relative tolerance is 10⁻¹⁰.

The analysis covers 160 paired comparisons × 2 losses × 3 grouping rules. Only aggregate scores were available for the four primary KANPM-DTA comparisons on Davis. The eight later comparisons and eight recovered KANPM-DTA comparisons on KIBA and Metz are descriptive. They enter the expanded rankings and the Peer errors sheet. The 960 primary intervals retain the original comparison set. Groupings with fewer than 20 groups are also descriptive. The intervals condition on fixed predictions, splits and comparison choices. They do not include uncertainty from retraining or model development.

## Build the grouped matrices from paired predictions

Run the following commands from S11 with a separate private input directory.

~~~sh
python -B peer_check/aggregate.py ../S01/Evaluation.xlsx paired group_sums.npz
python -B peer_check/check_intervals.py ../S01/Evaluation.xlsx --group-sums group_sums.npz
~~~

The input directory contains 12 numeric archives named by lowercase panel and setting, such as davis_warm.npz and kiba_cold_both.npz. Each must represent the same ordered test pairs across all methods. Check the row IDs before exporting arrays. The keys are:

- models, a Unicode vector of paired comparator names in alphabetic order, matching the workbook exactly
- connectivity, scaffold and sequence, integer or Unicode group vectors, one entry per test pair
- y, a vector of the test outcomes, near, a matrix of predictions with pairs as rows and fits as columns, and peer_0 through peer_N in models order, each a vector or a matrix with the same row order

If differences have already been computed, replace the responses and predictions with deltas, a pairs-by-2K matrix of loss differences for K methods in the specified order. The group builder checks counts and method names. To reproduce the exact sampling stream use the original group order. The prediction files and the new group sums must remain outside the repository because a singleton group can reveal an individual contrast.
