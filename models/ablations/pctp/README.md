# Table 11 · Patient-conditioned trajectory

Each variant contains a configuration and three seed indexes. The indexes resolve all required files relative to the repository root, including shared weights.

| ID | Change | Files per seed | New files across seeds |
|---|---|---:|---:|
| [P_141](P_141/) | 141 + embedding | 39 | 3 |
| [P_141_cap](P_141_cap/) | 141, wider | 39 | 3 |
| [P_no_ID](P_no_ID/) | No embedding | 39 | 3 |
| [P_mean_ID](P_mean_ID/) | Mean embedding | 39 | 0 |
| [P_141_noID](P_141_noID/) | 141, no embedding | 39 | 3 |
| [P_ends](P_ends/) | Two outputs | 39 | 3 |
| [P_mid0](P_mid0/) | lambda_p=0 | 39 | 3 |
| [P_mid10](P_mid10/) | lambda_p=0.10 | 39 | 3 |
| [P_mid25](P_mid25/) | lambda_p=0.25 | 39 | 3 |
| [P_mid100](P_mid100/) | lambda_p=1.00 | 39 | 3 |
| [P_equal_steps](P_equal_steps/) | Equal step weights | 39 | 3 |
| [P_mse](P_mse/) | Squared error | 39 | 3 |
| [P_mae](P_mae/) | Absolute error | 39 | 3 |
