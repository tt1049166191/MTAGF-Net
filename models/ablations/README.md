# MTAGF-Net ablations

The [88 configurations](variants.csv) correspond to the paper. They cover 76 ablation comparisons, one six-path reference, seven CPFN inference masks and four training-population comparisons. The [experiment index](../common/index/experiments.csv) links each configuration to a table. See the [results guide](../common/RESULTS.md) for metric definitions.

Each [variant](variants.csv) has a configuration in `src/config.json` and a separate weights index for seeds 42, 43 and 44. An index lists the complete set of required files, including unchanged branches borrowed from [MTAGF-Net](../MTAGF-Net/) or a related variant. Paths are relative to the repository root. A count of zero new files means that existing weights are sufficient.

| Paper location | Configurations | Additional files |
|---|---:|---:|
| [Table 7 · Input channels](inputs/) | 3 | 351 |
| [Table 8 · Branch combinations](components/) | 14 | 0 |
| [Table 9 · Personal encoder and residual paths](encoder/) | 9 in Table 9, 3 in Table 10 | 864 |
| [Table 10 · Six personal directions and individual deletions](directions/) | 4 new, 3 reused | 288 |
| [Table 11 · Two-stage personal head](head/) | 4 | 144 |
| [Table 12 · CPFN interaction, readout and directional masks](cpfn/) | 28 | 126 |
| [Table 13 · Individual trajectory](itp/) | 7 | 219 |
| [Table 14 · Patient-conditioned trajectory](pctp/) | 12 | 33 |
| [Figure 9 and Table 15 · Fusion weights](fusion/) | Weight sweep | 0 |
| [Table 16 · Training population](transfer/) | 4 | 180 |

The 14 proper branch subsets plus the main model give all 15 combinations in Table 8. `Only_L` is MTAGF-Net-P. `Only_LM` adds ITP. They share the same personal branch. Codes L, C, M and P in experiment IDs denote the personal point predictor, CPFN, ITP and PCTP respectively.

Use the [forecast example](../MTAGF-Net/README.md) with the variant ID as `name`, for example `Forecast("540", 60, 42, name="CP_drop_I_G")`. Use a full checkout or include all referenced directories. The four extension-only variants apply at 60 minutes. Files named `exclude_540.pt` are trained without participant 540. The personal predictors still use the participant’s own records.

- `CP_drop_I_G` deletes the insulin-to-glucose path before refitting. `CP_zero_I_G` masks it in the fitted six-direction predictor. `CP_zero_all` blocks all six messages. The receiver states remain available.
- `CP_unit` trains with unit gates and retains projections. `CP_none` removes the six messages before refitting.
- [Fusion sweep](fusion/weight_sweep.csv) reports differences from the reference in each period. Only fitted test weights are distributed. Validation-period checkpoints are excluded. Use `blend_weights` and the optional `coefficients` argument of the full forecast to vary weights without retraining.

[Results by seed](../common/index/ablation_by_seed.csv) · [Parameters and paired intervals](../common/index/chapter_results.csv) · [Clinical outcomes](../common/index/clinical_summary.csv) · [Clinical comparisons](../common/index/clinical_paired.csv) · [Directional effects](../common/index/directional_effects.csv)

The original multiple-comparison adjustment includes 341 contrasts per outcome. We retain the original adjustment when reporting the subset in the paper. The [Table 10 comparison](../common/index/table10_directions.csv) uses the six-path reference and a [separate set of 12 paired contrasts](../common/index/table10_paired.csv).
