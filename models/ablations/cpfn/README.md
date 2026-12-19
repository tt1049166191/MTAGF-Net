# Table 11 · CPFN interaction, readout and directional masks

Each variant contains a configuration and three seed indexes. The indexes resolve all required files relative to the repository root, including shared weights.

| ID | Change | Files per seed | New files across seeds |
|---|---|---:|---:|
| [CP_static](CP_static/) | Static gates | 39 | 6 |
| [CP_unit](CP_unit/) | Unit gates | 39 | 6 |
| [CP_none](CP_none/) | No interaction | 39 | 6 |
| [CP_shared](CP_shared/) | Shared gate | 39 | 6 |
| [CP_scalar](CP_scalar/) | Scalar gates | 39 | 6 |
| [CP_identity](CP_identity/) | Identity projections | 39 | 6 |
| [CP_concat](CP_concat/) | Residual MLP | 39 | 6 |
| [CP_attention](CP_attention/) | Self-attention | 39 | 6 |
| [CP_fixed_alpha](CP_fixed_alpha/) | Fixed alpha=0.5 | 39 | 6 |
| [CP_no_self](CP_no_self/) | No self skips | 39 | 6 |
| [CP_temp1](CP_temp1/) | tau=1 | 39 | 6 |
| [CP_temp4](CP_temp4/) | tau=0.25 | 39 | 6 |
| [CP_linear](CP_linear/) | Linear readout | 39 | 6 |
| [CP_no_skip](CP_no_skip/) | No glucose skip | 39 | 6 |
| [CP_no_skip_cap](CP_no_skip_cap/) | Wider, no skip | 39 | 6 |
| [Experts](Experts/) | Three experts | 39 | 6 |
| [CP_drop_G_I](CP_drop_G_I/) | Remove G to I and refit | 39 | 6 |
| [CP_zero_G_I](CP_zero_G_I/) | Mask G to I at inference | 39 | 0 |
| [CP_drop_G_M](CP_drop_G_M/) | Remove G to M and refit | 39 | 6 |
| [CP_zero_G_M](CP_zero_G_M/) | Mask G to M at inference | 39 | 0 |
| [CP_drop_I_G](CP_drop_I_G/) | Remove I to G and refit | 39 | 6 |
| [CP_zero_I_G](CP_zero_I_G/) | Mask I to G at inference | 39 | 0 |
| [CP_drop_I_M](CP_drop_I_M/) | Remove I to M and refit | 39 | 6 |
| [CP_zero_I_M](CP_zero_I_M/) | Mask I to M at inference | 39 | 0 |
| [CP_drop_M_G](CP_drop_M_G/) | Remove M to G and refit | 39 | 6 |
| [CP_zero_M_G](CP_zero_M_G/) | Mask M to G at inference | 39 | 0 |
| [CP_drop_M_I](CP_drop_M_I/) | Remove M to I and refit | 39 | 6 |
| [CP_zero_M_I](CP_zero_M_I/) | Mask M to I at inference | 39 | 0 |
| [CP_zero_all](CP_zero_all/) | Mask all paths at inference | 39 | 0 |
| [CP_one_all](CP_one_all/) | Set gates to one at inference | 39 | 0 |
