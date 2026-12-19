# Figure 10 and Table 12 · Fusion weights

Each variant contains a configuration and three seed indexes. The indexes resolve all required files relative to the repository root, including shared weights.

| ID | Change | Files per seed | New files across seeds |
|---|---|---:|---:|
| [Old_inner](Old_inner/) | w = 0.50 | 39 | 0 |
| [Old_outer](Old_outer/) | q = 0.35 | 39 | 0 |
| [Old_both](Old_both/) | w = 0.50 and q = 0.35 | 39 | 0 |
| [Share_M](Share_M/) | Total trajectory share to ITP | 38 | 0 |
| [Share_P](Share_P/) | Total trajectory share to PCTP | 27 | 0 |

[Validation and test sweep](weight_sweep.csv). Only the blending coefficients change.
