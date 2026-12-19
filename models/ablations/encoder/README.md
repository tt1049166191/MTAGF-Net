# Table 8 · Personal encoder and residual paths

The four `L_drop_*` controls start with four personal links and retain three. For the six-link reference and six individual deletions in Table 9 see [directions](../directions/).

Each variant contains a configuration and three seed indexes. The indexes resolve all required files relative to the repository root, including shared weights.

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
| [L_six_project](L_six_project/) | Six projections | 39 | 72 |
| [L_six_dynamic](L_six_dynamic/) | Six gated projections | 39 | 72 |
| [L_dynamic](L_dynamic/) | Four gated identities | 39 | 72 |
| [L_project_ref](L_project_ref/) | Four projections | 39 | 72 |
| [L_fixed_alpha](L_fixed_alpha/) | Fixed a_i=0.5 | 39 | 72 |
| [L_no_self](L_no_self/) | No I/M skips | 39 | 72 |
| [L_bn](L_bn/) | No batch norm. | 39 | 72 |
| [L_token_lstm](L_token_lstm/) | LSTM fusion | 39 | 72 |
| [L_drop_G_I](L_drop_G_I/) | Remove G to I and refit | 39 | 72 |
| [L_zero_G_I](L_zero_G_I/) | Mask G to I at inference | 39 | 0 |
| [L_drop_G_M](L_drop_G_M/) | Remove G to M and refit | 39 | 72 |
| [L_zero_G_M](L_zero_G_M/) | Mask G to M at inference | 39 | 0 |
| [L_drop_I_M](L_drop_I_M/) | Remove I to M and refit | 39 | 72 |
| [L_zero_I_M](L_zero_I_M/) | Mask I to M at inference | 39 | 0 |
| [L_drop_M_I](L_drop_M_I/) | Remove M to I and refit | 39 | 72 |
| [L_zero_M_I](L_zero_M_I/) | Mask M to I at inference | 39 | 0 |
| [L_zero_all](L_zero_all/) | Mask all paths at inference | 39 | 0 |
