# MTAGF-Net

MTAGF-Net (Memory- and Trajectory-Augmented Glucose Forecasting Network) predicts blood glucose **30 and 60 minutes ahead** from glucose readings, insulin delivery and meal records. It combines a personal forecast with one learned across patients, uses past prediction errors in similar situations to correct the result, and blends it with a glucose trajectory estimated for that patient.

[Model code](models/MTAGF-Net/README.md) · [13 baselines](models/baselines/README.md) · [Ablations](models/ablations/README.md) · [Requirements](requirements.txt)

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
- **Split.** We split each participant’s official training period chronologically into 80% training and 20% validation. We reserved roughly the last 15% of the internal training windows for calibration and checks, selected epoch counts on validation data and refitted on the full official training period. Testing used later records from the same participants.

</details>

### Experiment results and weights

- [Experiment list](models/common/index/experiments.csv) · [Paper tables and figures](models/common/index/paper_map.csv)
- [Model comparison](models/common/index/overall_summary.csv) · [Results by seed](models/common/index/overall_by_seed.csv) · [Ablations](models/common/index/chapter_results.csv) · [Trajectory weight sweep](models/common/index/trajectory_weights.csv)
- [Checkpoint inventory](models/common/index/weights.csv) · [File checksums](models/common/index/SHA256SUMS.txt)

<details>
<summary>Results by paper table</summary>

| Tables | Files |
|---|---|
| 1–2 | [Model settings](models/MTAGF-Net/src/config.json) · [MAFC coefficients](models/MTAGF-Net/src/mafc_coefficients.json) |
| 3–4 | [Parameter counts](models/common/index/network_parameters.csv) · [Paired comparisons](models/common/index/baseline_contrasts.csv) · [Sign tests](models/common/index/sign_tests.csv) |
| 5–6 | [16 ablations and nine trajectory weights](models/ablations/README.md) |
| 7 and Fig. 11 | [Errors by glucose range](models/common/index/range_summary.csv) · [Clarke zones](models/common/index/clarke_by_seed.csv) |
| 8 | [Warnings](models/common/index/warning_by_seed.csv) · [Event counts](models/common/index/figure_events.csv) · [Paired differences](models/common/index/clinical_paired.csv) |
| 9 | [TIR, LBGI and HBGI](models/common/index/risk_summary.csv) |

Each participant contributes equally to each run. We report the mean and sample standard deviation across seeds 42, 43 and 44. We selected the trajectory weight of 0.35 on development data for 60 minutes and adopted it at 30 minutes after reviewing test results. This retrospective choice may affect the 30-minute estimate.

</details>

<details>
<summary>Checkpoint directories and verification</summary>

The repository contains 1,560 PyTorch checkpoints (6.68 GB). Each model stores its `.pt` files under `weights/seed_42/`, `weights/seed_43/` and `weights/seed_44/`. Each seed’s `index.csv` lists paths relative to the repository root, including any components shared with the full model. In the inventory, a blank participant or horizon means the component is shared across that dimension.

| Group | Checkpoints | Location |
|---|---:|---|
| MTAGF-Net | 189 | [Main model weights](models/MTAGF-Net/weights/) |
| Ablations | 579 | [Variant directories](models/ablations/) |
| Other neural baselines | 720 | [Baseline directories](models/baselines/) |
| DRTF | 72 | [Seed 42](models/baselines/DRTF/weights/seed_42/) · [Seed 43](models/baselines/DRTF/weights/seed_43/) · [Seed 44](models/baselines/DRTF/weights/seed_44/) |

DRTF accounts for 5.96 GB. Each seed has a `30min/` and a `60min/` directory with 12 patient-specific checkpoints each. For example, `models/baselines/DRTF/weights/seed_42/30min/patient_540.pt` is ready to load directly.

To download only MTAGF-Net and the shared code and indexes, use a sparse checkout.

```bash
git clone --filter=blob:none --sparse https://github.com/tt1049166191/MTAGF-Net.git
cd MTAGF-Net
git sparse-checkout set models/MTAGF-Net models/common
```

To add just the DRTF weights for seed 42 at 30 minutes, run `git sparse-checkout add models/baselines/DRTF/weights/seed_42/30min`. Run `git sparse-checkout disable` to download the remaining files.

RBF-SVR support vectors contain training features. Fit RBF-SVR locally once per participant and horizon, and rebuild the MAFC residual memory from authorized training records. Persistence requires no weights.

With a full checkout, verify file sizes and SHA-256 hashes from the repository root. After installing the dependencies below, use the second command to load every checkpoint on the CPU and test it on synthetic inputs.

```bash
python models/common/verify_weights.py
python models/common/check_models.py --weights
```

</details>

## Setup and checks

With Python 3.10, run `python models/common/check_results.py` to recompute the summaries for Tables 3, 5 and 6 using only the standard library.

We used Python 3.10.19 and PyTorch 2.10.0 with CUDA 13.0. The following commands install the dependencies and test the model architectures with synthetic inputs.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python models/common/check_models.py
```

Both checks run on the CPU without OhioT1DM or pretrained weights. The architecture tests require the baseline source files. The full training pipeline from raw XML is not included.

## Citation and contact

Hanlin Wang, Hong Lan, Yongwen Zhou and Chaofan Wang. *Multimodal Blood Glucose Forecasting with Memory-Augmented Correction and Patient-Conditioned Trajectory Mixing.*

Commercial use of our original code or model weights requires prior permission. For questions and permission requests, contact [13625715886@163.com](mailto:13625715886@163.com). Third-party components retain their own licenses.
