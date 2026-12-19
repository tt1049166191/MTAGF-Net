# MTAGF-Net ablations

The table below groups the reported experiments with additional controls. The [experiment index](../common/index/experiments.csv) distinguishes these controls from the rows reported in the paper.

Each [variant](variants.csv) has a configuration in `src/config.json` and a separate weights index for seeds 42, 43 and 44. An index lists the complete set of required files, including unchanged branches borrowed from [MTAGF-Net](../MTAGF-Net/) or a related variant. Paths are relative to the repository root. A count of zero new files means that existing weights are sufficient.

| Paper location | Configurations | Additional files |
|---|---:|---:|
| [Table 7 · Branch combinations](components/) | 15 | 0 |
| [Table 8 · Personal encoder and residual paths](encoder/) | 25 | 1,440 |
| [Table 9 · Six personal directions and individual deletions](directions/) | 4 new, 3 reused | 288 |
| [Table 10 · Two-stage personal head](head/) | 5 | 216 |
| [Table 11 · CPFN interaction, readout and directional masks](cpfn/) | 30 | 132 |
| [Table 12 · Individual trajectory](itp/) | 8 | 255 |
| [Table 13 · Patient-conditioned trajectory](pctp/) | 13 | 36 |
| [Figure 9 and Table 14 · Fusion weights](fusion/) | 5 | 0 |
| [Table 15 · Training population](transfer/) | 6 | 324 |
| [Section 4.3 · Input channels](inputs/) | 3 | 351 |

The 14 proper branch subsets plus the main model give all 15 combinations in Table 7. The components folder also contains the joint endpoint-supervision control. `Only_L` is MTAGF-Net-P. `Only_LM` adds ITP. They share the same personal branch. Codes L, C, M and P in experiment IDs denote the personal point predictor, CPFN, ITP and PCTP respectively.

Use the [forecast example](../MTAGF-Net/README.md) with the variant ID as `name`, for example `Forecast("540", 60, 42, name="CP_drop_I_G")`. Use a full checkout or include all referenced directories. The four extension-only variants apply at 60 minutes. Files named `exclude_540.pt` are trained without participant 540. The personal predictors still use the participant’s own records.

- `CP_drop_I_G` deletes the insulin-to-glucose path before refitting. `CP_zero_I_G` masks it in the fitted six-direction predictor. `CP_zero_all` blocks all six messages. The receiver states remain available.
- `CP_unit` trains with unit gates. `CP_one_all` sets the gates to one at inference. Both retain projections. `CP_none` omits the entire interaction and refits.
- `L_zero_*` rows use the matched CPU reference `L_fp32`. Load the unmasked control with `Forecast("540", 60, 42, name="L_fp32")`. Both this control and the personal masks encode batches of 256 on CPU before fusion. The personal encoder has four identity paths and no dynamic gates.
- [Fusion sweep](fusion/weight_sweep.csv) reports differences from the reference in each period. Only fitted test weights are distributed. Validation-period checkpoints are excluded. Use `blend_weights` and the optional `coefficients` argument of the full forecast to vary weights without retraining.

[Results by seed](../common/index/ablation_by_seed.csv) · [Parameters and paired intervals](../common/index/chapter_results.csv) · [Clinical outcomes](../common/index/clinical_summary.csv) · [Clinical comparisons](../common/index/clinical_paired.csv) · [Directional effects](../common/index/directional_effects.csv)

The original multiple-comparison adjustment includes 341 contrasts per outcome. This repository indexes the configurations selected for the paper and related controls. The original adjustment has been retained. The [Table 9 comparison](../common/index/table9_directions.csv) is descriptive and is indexed separately.
