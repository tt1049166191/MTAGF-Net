# Experimental results

Open the [Excel workbook](../../Experimental_Results.xlsx) and select a worksheet on `00_Index`. The [paper map](index/paper_map.csv) lists the files behind the paper tables. For a single experiment, find its directory in the [catalogue](index/result_catalogue.csv) and open `results.csv`. Examples include the [main model](../MTAGF-Net/results.csv), [ACDL](../baselines/ACDL/results.csv) and [CPFN with all messages masked](../ablations/cpfn/CP_zero_all/results.csv).

## Finding a result

| Question | Files |
|---|---|
| How many targets qualified for each stage? | [Mask30 totals](index/mask30_splits.csv), [windows by patient](index/patient_windows.csv), [glucose bands and covered days](index/glucose_band_counts.csv) |
| Which training settings and network sizes were used? | [Settings](index/training_settings.csv), [schedule by seed](index/training_schedule.csv), [parameter counts](index/network_parameters.csv) |
| How did the models perform on the test records? | [All 202 experiment and horizon combinations](index/result_summary.csv), [598 evaluation rows](index/all_seeds.csv), [7,176 patient summaries](index/patient_seed_metrics.csv) |
| Which validation scores are available? | [438 evaluation rows](index/validation_by_seed.csv), [5,256 patient summaries](index/validation_patient_seed.csv) |
| How do the baselines compare? | [Table 4](index/overall_summary.csv), [RMSE and best baseline by patient](index/patient_rmse.csv), [paired RMSE differences](index/baseline_contrasts.csv), [baseline adaptations](../baselines/settings.md) |
| What are the clinical outcomes? | [Clarke zones](index/clarke_zones.csv), [zone differences](index/clarke_differences.csv), [warnings](index/warning_summary.csv), [clinical summaries](index/clinical_summary.csv), [paired comparisons](index/clinical_paired.csv) |
| What changed in each ablation? | [Grouped configurations](../ablations/), [active branches and paired differences](index/chapter_results.csv), [six-path results](index/table10_directions.csv), [six-path contrasts](index/table10_paired.csv) |
| How were the weights chosen? | [Calibration and replay](../ablations/fusion/), [predictor shares](index/blending.csv), [sensitivity sweep](../ablations/fusion/weight_sweep.csv) |

The 103 experiment names map to 102 directories. MTAGF-Net and MTAGF-Net-P share a directory. In statistical files `Full` denotes MTAGF-Net and `Only_L` denotes MTAGF-Net-P. The same personal predictor appears under both its comparison and component names. `Patch Transformer` denotes the local PatchTST implementation. Counts of evaluation rows include reused predictions and inference controls.

The [88 variants](../ablations/variants.csv) cover 76 ablation comparisons, one six-path reference, seven CPFN inference masks and four training-population comparisons. `H_end`, `H_global`, `H_last` and `H_local` change only the 60-minute extension. Excluding a patient from a shared predictor still leaves that patient's training history available to the personal predictors.

## Reading the scores

- In `results.csv`, `scope=cohort` gives each run and the mean and sample SD across seeds 42, 43 and 44. `scope=patient` gives each participant's scores per run. The [patient file](index/patient_seed_metrics.csv) also contains event counts, separate Clarke zones and risk indices. Event rates and lead times in the model tables appear only for the cohort.
- Persistence and RBF-SVR have one deterministic result per horizon. The seed and SD fields are empty. The older [experiment index](index/experiments.csv) keeps three entries for compatibility, marked `seed_role=compatibility_copy`. Use [all_seeds.csv](index/all_seeds.csv) for analysis.
- Test windows come from the official test files. Validation scores use the later sensitivity windows within the official training period, 3,206 at 30 minutes and 3,101 at 60 minutes. Only configurations evaluated on those windows have validation rows. The training stages overlap. Target counts are shared across seeds and models.
- Compute each patient's RMSE and MAE in mg/dL and mean absolute relative difference (MARD) in percent. Average across patients with equal weights within each run, then across runs. Differences use unrounded values. A positive RMSE change means the variant has higher error than its stated reference. Neural parameter counts exclude inactive predictors.
- A CSV field ending in `_pct` uses a scale of 0 to 100. `_pp` denotes percentage points. The workbook formats rates as percentages. In the mixed-metric table on `17_Statistics` the values retain the CSV units. TIR covers 70 to 180 mg/dL inclusive. TIR bias is predicted minus observed TIR.
- LBGI and HBGI are the low and high blood glucose indices. At 60 minutes one participant in each of two runs had forecasts outside the risk transform's domain, DRTF seed 43 and Patch Transformer seed 42. Both indices are blank for the affected patients, runs and corresponding across-seed means. The other scores remain available. A blank never denotes zero.

## Events and uncertainty

A low or high event requires at least 15 minutes below 70 or above 180 mg/dL, respectively, with gaps no longer than 15 minutes. Detection uses events with matched targets. Advance warning uses the subset with a known onset and requires a warning before onset. We pool event counts across patients within each seed. Lead time is the mean of the seed-specific median times among successful warnings. U/day is the number of unmatched alarms divided by the total covered patient-days. An alarm groups positive predictions of the same type up to 15 minutes apart.

In Table 4, the best baseline is the one with the lowest mean RMSE among the 13 baselines for the same patient and horizon. The reduction equals its RMSE minus that of MTAGF-Net, calculated before rounding. The baseline contrast is model A minus model B. The Holm adjustment for MTAGF-Net versus ACDL covers both horizons. The wider clinical analysis retains the original adjustment over 341 comparisons per outcome. The six personal deletions at two horizons form a separate family of 12. Each analysis records its own reference and adjustment where applicable.

## Directional paths and calibration

In direction codes G, I and M stand for glucose, insulin and meals. The first letter identifies the source. `I_G` reads insulin to glucose. The personal encoder uses four identity residual paths. Table 10 starts with six paths and refits each deletion. The old `table9` command remains an alias for `table10`.

For CPFN, `CP_drop` removes a path and refits, `CP_zero` suppresses the fitted message at inference and `CP_unit` trains with unit gates while retaining the projections. The [mask comparison](index/gate_masks.csv) includes the full six-path reference.

| Analysis | Aggregate data |
|---|---|
| Directional effects | [Overall](index/directional_effects.csv), [by patient](index/direction_by_patient.csv), [receiver coefficients](index/gate_alpha.csv) |
| Gate distributions | [By patient and seed](index/gate_patient_seed.csv), [features](index/gate_features.csv), [features by patient](index/gate_features_patient.csv) |
| Event timing | [Coverage](index/gate_coverage.csv), [CPFN masks](index/gate_context.csv), [paired effects](index/gate_perturbations.csv), [patient summaries](index/gate_strata_patient.csv) |
| Horizon comparisons | [All eligible origins](index/gate_horizons.csv), [matched origins](index/gate_matched_horizons.csv) |

The released fusion weights use the `final_architecture` rows in [recalibration.csv](../ablations/fusion/recalibration.csv).

## Verifying the files

Run these commands from the repository root with Python 3.10 or later. Both use the standard library and leave the files unchanged.

~~~bash
python models/common/check_results.py
python models/common/result_tables.py
~~~

To rebuild the 102 model tables and `result_summary.csv` from the published CSV inputs, run `python models/common/result_tables.py --write`. The workbook is a snapshot of the published results. The repository excludes source XML, time-stamped glucose values, feature caches and individual forecast sequences. See the [data access instructions](../../README.md#data-index) for the original records.
