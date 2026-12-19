# Figure 9 and Table 14 · Fusion weights

Each variant contains a configuration and three seed indexes. The indexes resolve all required files relative to the repository root, including shared weights.

| ID | Change | Files per seed | New files across seeds |
|---|---|---:|---:|
| [Old_inner](Old_inner/) | w = 0.50 | 39 | 0 |
| [Old_outer](Old_outer/) | q = 0.35 | 39 | 0 |
| [Old_both](Old_both/) | w = 0.50 and q = 0.35 | 39 | 0 |
| [Share_M](Share_M/) | Total trajectory share to ITP | 38 | 0 |
| [Share_P](Share_P/) | Total trajectory share to PCTP | 27 | 0 |

[Validation and test sweep](weight_sweep.csv). Only the blending coefficients change.

## How the weights were obtained

The reference coefficients were calibrated during development and carried forward as the predictors changed. We repeated the same procedure using the final architecture as a sensitivity check. The refit does not change the released configuration.

1. Use only the calibration part of the official training files (5,883 windows at 30 minutes and 5,719 at 60). At each horizon let E be the matrix of forecast errors for one patient and seed, with columns for MTAGF-Net-P, CPFN, ITP and PCTP. Average EᵀE divided by that patient's window count equally over 12 patients and three seeds. For any coefficient vector a summing to one, the calibration MSE is aᵀQa, where Q is this average.
2. Initially give both point predictors equal shares. Fit a nonnegative weighted average of their mean, ITP and PCTP by minimising calibration MSE. Denote their respective shares by r, μ and ν, with r + μ + ν = 1. The second-stage ITP weight is β = μ / (r + μ).
3. Keep β fixed at each horizon. Search for a common w and q across both horizons on a grid from 0 to 1 in steps of 0.05. Minimise the sum of the two MSEs, each divided by the initial minimum for its horizon. ITP contributes (1 − q)β to the final forecast.
4. Evaluate the two frozen sets of coefficients on the same final-architecture predictions. The later validation segment and the test files are excluded from the calibration objective. Development included inspection of test results.

From the repository root, run the following command with NumPy installed.

~~~bash
python models/ablations/fusion/replay_calibration.py
~~~

[Aggregate error cross-products](calibration_moments.json) reproduce the coefficient calculations without individual records. [Calibration and evaluation results](recalibration.csv) report mean RMSE in mg/dL over the 12 patients and three seeds. Both RMSE columns use the final architecture. The initial MSE column refers to the predictors used to estimate each set of weights. The script verifies the coefficients, including the four shares in the main configuration. Recomputing the development matrices and validation scores from scratch would require the earlier fitted predictors and licensed records.
