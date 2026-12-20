# MTAGF-Net

The Multiscale Trajectory-Augmented Glucose Forecasting Network predicts glucose 30 and 60 minutes ahead. It combines a personal point forecast (MTAGF-Net-P), a cross-patient point forecast (CPFN) and two trajectory estimates (ITP and PCTP). All four predictors use only historical information available at the forecast origin.

[Main model](models/MTAGF-Net/) · [88 paper variants](models/ablations/) · [13 baselines](models/baselines/) · [Dependencies](requirements.txt)

## Experimental results

[Download the Excel workbook](https://github.com/tt1049166191/MTAGF-Net/raw/refs/heads/main/Experimental_Results.xlsx) or [browse the results guide](models/common/RESULTS.md). The workbook follows Tables 2 to 16. Its first sheet links to results by topic. Table 7 covers input channels, Table 10 covers the personal residual paths and Table 12 covers CPFN.

Each model directory contains a `results.csv` file. The [catalogue](models/common/index/result_catalogue.csv) maps 103 experiment names to 102 directories. MTAGF-Net and MTAGF-Net-P share one directory. The 88 paper variants include 76 ablation comparisons. The [per-run table](models/common/index/all_seeds.csv) and [patient summaries](models/common/index/patient_seed_metrics.csv) cover the 30- and 60-minute horizons where applicable.

## Main model

Patient-averaged test RMSE in mg/dL for each training seed. The [fusion weights](models/ablations/fusion/#how-the-weights-were-obtained) were calibrated on the final architecture using only the designated windows in the official training files.

| Model | Horizon | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|---:|
| MTAGF-Net | 30 min | 17.430 | 17.516 | 17.457 | 17.467 |
| MTAGF-Net | 60 min | 29.182 | 29.360 | 29.312 | 29.285 |
| MTAGF-Net-P | 30 min | 18.553 | 18.480 | 18.679 | 18.571 |
| MTAGF-Net-P | 60 min | 30.977 | 30.910 | 31.113 | 31.000 |

[Baseline comparison](models/common/index/overall_summary.csv) · [RMSE by patient](models/common/index/patient_rmse.csv) · [By seed](models/common/index/all_seeds.csv) · [Clinical outcomes](models/common/index/clinical_summary.csv) · [Paper index](models/common/index/paper_map.csv)

## Data index

**We do not distribute OhioT1DM.** [Request access from the dataset provider](https://webpages.charlotte.edu/rbunescu/data/ohiot1dm/OhioT1DM-dataset.html) and follow its terms. Keep the XML files outside this repository. See [Marling and Bunescu (2020)](https://ceur-ws.org/Vol-2675/paper11.pdf) for the dataset description.

OhioT1DM 2020 provides a training file (`<participant>-ws-training.xml`) and a test file (`<participant>-ws-testing.xml`) for each of 12 participants. The [file index](models/common/index/ohiot1dm.csv) lists all 24 filenames and the Mask30 window counts by participant.

| Forecast horizon | Training windows | Test windows |
|---|---:|---:|
| 30 min | 127,775 | 30,824 |
| 60 min | 125,972 | 30,341 |

<details>
<summary>Mask30 window selection and chronological split</summary>

- **History.** Use 48 five-minute bins of glucose, 288 of insulin delivery and 72 of meals. Require at least six bins with fresh glucose readings, 24 hours of event history and complete basal records.
- **Missing values.** A gap longer than 30 minutes starts a new segment. At each bin end, use the latest available reading from that segment if it is at most 30 minutes old. Otherwise, use the training mean and mark the bin as missing. A reading is fresh if it is less than five minutes old.
- **Targets.** Match the 30- and 60-minute targets first. Choose the nearest measurement within 2.5 minutes of each target time, favouring the earlier reading in a tie. Each reading must follow the forecast origin, stay in its segment and occur at most once per window. An origin can qualify for both horizons.
- **Split.** The first 80% of each official training period forms the initial training interval. The remaining 20% is internal validation. For the fusion study we expanded branch fitting through approximately the first 65% of validation windows, then divided the remainder chronologically between calibration and sensitivity analysis (approximately 65% and 35%). Windows crossing boundaries are excluded as appropriate. The final refit uses the full official training file. Testing uses later records from the same participants. See [window counts](models/common/index/mask30_splits.csv).

</details>


## Checkpoints

The [inventory](models/common/index/weights.csv) lists 3,114 distinct PyTorch files (7.16 GB). Checkpoints are available directly as .pt files. Each seed directory has an index with paths from the repository root. Shared files are stored once. The training seeds are 42, 43 and 44.

| Group | Files | Location |
|---|---:|---|
| MTAGF-Net including MTAGF-Net-P | 117 | [Main weights](models/MTAGF-Net/weights/) |
| Additional ablation weights | 2,205 | [Grouped variants](models/ablations/) |
| Other neural baselines | 720 | [Baseline directories](models/baselines/) |
| DRTF | 72 | [DRTF by seed and horizon](models/baselines/DRTF/weights/) |

RBF-SVR requires local fitting because support vectors contain training features. Persistence has no weights. The [reproduction guide](models/MTAGF-Net/README.md#reproduce-from-xml) covers XML preprocessing, refitting the final MTAGF-Net and evaluating released weights for the main model, MTAGF-Net-P and [Table 10](models/ablations/directions/). Source XML, private feature caches and individual forecast series are excluded. Development included inspection of test results. The estimates are retrospective and require independent validation.

To fetch only the main model and the indexes, run

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/tt1049166191/MTAGF-Net.git
cd MTAGF-Net
git sparse-checkout set models/MTAGF-Net models/common
```

Add the ablation tree with `git sparse-checkout add models/ablations`. Use `git sparse-checkout disable` for all files at the current revision.

## Setup and verification

We used Python 3.10.19 and PyTorch 2.10.0 with CUDA 13.0. The following commands assume a full checkout. The first two checks use only the Python standard library. Model checks use synthetic inputs on the CPU.

```bash
python models/common/check_results.py
python models/common/result_tables.py
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python models/common/verify_weights.py
python models/common/check_models.py --weights
python models/ablations/fusion/replay_calibration.py
```

[File checksums](models/common/index/SHA256SUMS.txt) cover all tracked checkpoints. For an individual example, see the [forecast loader](models/MTAGF-Net/README.md).

## Citation and contact

Hanlin Wang, Hong Lan, Yongwen Zhou and Chaofan Wang. *Multiscale blood glucose forecasting with personal and cross-patient point and trajectory predictors.*

Commercial use of our original code or model weights requires prior permission. Contact [13625715886@163.com](mailto:13625715886@163.com). Third-party components retain their own licenses.
