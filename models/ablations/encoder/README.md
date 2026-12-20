# Table 9 · Personal encoder and residual paths

For the six-link reference and six individual deletions in Table 10 see [directions](../directions/).

Each variant includes `results.csv`, a configuration and three seed indexes. The indexes resolve all required files relative to the repository root, including shared weights.

| ID | Change | Files per seed | New files across seeds |
|---|---|---:|---:|
| [L_none](L_none/) | MSC-ModernTCN without personal links | 39 | 72 |
| [L_lstm4](L_lstm4/) | LSTM with four personal links | 39 | 72 |
| [L_lstm0](L_lstm0/) | LSTM without personal links | 39 | 72 |
| [L_lag](L_lag/) | Longest windows | 39 | 72 |
| [L_clock](L_clock/) | No clock | 39 | 72 |
| [L_restore_I_G](L_restore_I_G/) | Add I->G | 39 | 72 |
| [L_restore_M_G](L_restore_M_G/) | Add M->G | 39 | 72 |
| [L_restore_both](L_restore_both/) | Six identity paths | 39 | 72 |
| [L_fixed_alpha](L_fixed_alpha/) | Fixed a_i=0.5 | 39 | 72 |
| [L_no_self](L_no_self/) | No I/M skips | 39 | 72 |
| [L_bn](L_bn/) | No batch norm. | 39 | 72 |
| [L_token_lstm](L_token_lstm/) | LSTM fusion | 39 | 72 |
