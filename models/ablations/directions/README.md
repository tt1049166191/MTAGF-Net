# Table 9 · Personal encoder directions

Start with six identity residual paths. Each deletion refits the personal predictor. The other three predictors and fusion weights remain fixed, including all six dynamic CPFN paths. Every row uses 311,638 parameters at 60 minutes. The final four-link model omits both I→G and M→G and appears in Table 8.

| Omitted direction | Configuration | Retained paths |
|---|---|---:|
| None | [L_restore_both](../encoder/L_restore_both/) | 6 |
| G→I | [L_six_minus_G_I](L_six_minus_G_I/) | 5 |
| G→M | [L_six_minus_G_M](L_six_minus_G_M/) | 5 |
| I→G | [L_restore_M_G](../encoder/L_restore_M_G/) | 5 |
| I→M | [L_six_minus_I_M](L_six_minus_I_M/) | 5 |
| M→G | [L_restore_I_G](../encoder/L_restore_I_G/) | 5 |
| M→I | [L_six_minus_M_I](L_six_minus_M_I/) | 5 |

A restore ID names the link added to the final four-link encoder. A six-minus ID names the link deleted from the six-link encoder. The older `L_drop_*` controls in [encoder](../encoder/) have only three paths. They are excluded from Table 9.

[All 42 scores](../../common/index/table9_directions.csv) · [Replay instructions](../../MTAGF-Net/README.md#reproduce-from-xml)
