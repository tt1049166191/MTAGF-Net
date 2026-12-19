# Table 10 · Two-stage personal head

Each variant contains a configuration and three seed indexes. The indexes resolve all required files relative to the repository root, including shared weights.

| ID | Change | Files per seed | New files across seeds |
|---|---|---:|---:|
| [L_shallow](L_shallow/) | Nonlinear readout | 39 | 72 |
| [H_global](H_global/) | Global only | 38 | 36 |
| [H_local](H_local/) | No fused state | 38 | 36 |
| [H_last](H_last/) | Anchor at CGM | 38 | 36 |
| [H_end](H_end/) | Only 60-min target | 38 | 36 |
