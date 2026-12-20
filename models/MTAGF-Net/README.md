# MTAGF-Net

MTAGF-Net-P (P for Personal) is the patient-specific encoder plus the two-stage prediction head. It uses only the target participant’s training history. The full model combines that prediction with CPFN, ITP and PCTP. Both names use the same underlying personal checkpoints.

[Results for both predictors](results.csv) include the per-run scores, means, sample SDs and patient summaries. The Table 8 configuration `Only_L` uses the same personal predictor as MTAGF-Net-P.

## Model files

| Module | Files per seed | Use |
|---|---:|---|
| [Personal encoder and readout](src/personal.py) | 12 | One per patient. Four identity paths into the two event channels, with two learned receiver coefficients. Outputs the 30-minute forecast and 66-value context. |
| [Extension](src/extension.py) | 12 | One per patient. Combines the normalized context with 24 recent history bins for the 60-minute forecast. |
| [CPFN](src/cpfn.py) | 2 | One per horizon. Six directional gates with a single readout. |
| [ITP](src/trajectory.py) | 12 | Individual trajectories from 215 historical features. Intermediate loss weight 0.25. |
| [PCTP](src/trajectory.py) | 1 | Pooled trajectories with an eight-value patient embedding. Intermediate loss weight 0.50. |

[Seed 42](weights/seed_42/index.csv) · [Seed 43](weights/seed_43/index.csv) · [Seed 44](weights/seed_44/index.csv) · [Fusion settings](src/config.json) · [ModernTCN license](src/MODERNTCN_LICENSE)

The point forecast gives MTAGF-Net-P a weight of 0.40 and CPFN a weight of 0.60. At the second stage, ITP receives a weight of 0.165216 at 30 minutes and 0.262239 at 60 minutes. PCTP contributes 40% of the final forecast, leaving ITP with effective shares of 9.91% and 15.73%. The [configuration](src/config.json) stores all four coefficients at full precision. The active parameter counts are 304,079 and 311,637, respectively.

We calibrated the weights on the final architecture, then kept them fixed when refitting the predictors on the full official training files. The [calibration procedure](../ablations/fusion/README.md#how-the-weights-were-obtained) and [replay script](../ablations/fusion/replay_calibration.py) explain how to recover the coefficients.

## Reproduce from XML

Install dependencies as described in the [root README](../../README.md). Run the following commands in `models/MTAGF-Net`. Replace the example directories with locations outside this checkout. Each of the 12 participants must have exactly one official training XML. For evaluation, also provide one official testing XML per participant. Apply for access separately. Keep inputs, caches and local fits private.

### Evaluate the fitted models

```bash
python -m src.reproduce prepare --xml /private/ohio --cache /private/mask30 --include-test
python -m src.reproduce evaluate --cache /private/mask30 --replay
python -m src.reproduce evaluate --cache /private/mask30 --model MTAGF-Net-P --replay
python -m src.reproduce evaluate --cache /private/mask30 --model table10 --replay
```

Table 10 needs the ablation directories too. Preparation checks the counts for each person and both horizons, including the [development splits](../common/index/mask30_splits.csv). Scaling parameters are estimated from training records. The testing history can include earlier training records. The evaluator prints aggregate RMSE in mg/dL, averaging patients equally within each seed, and compares it to the [reference scores](../common/index/experiments.csv). CUDA replay checks a tolerance of 0.0001 mg/dL. Omit `--replay` for CPU inference with different numerical precision.

### Refit the final MTAGF-Net

```bash
python -m src.reproduce prepare --xml /private/ohio --cache /private/mask30
python -m src.reproduce train --cache /private/mask30 --fitted /private/refit
python -m src.reproduce prepare --xml /private/ohio --cache /private/mask30 --include-test
python -m src.reproduce evaluate --cache /private/mask30 --fitted /private/refit --replay
```

Use an empty output directory. Training reads only the training caches. The [117-row schedule](../common/index/training_schedule.csv) fixes each initialisation seed, epoch count and cosine period for the final fits. It does not repeat development searches. The point models and PCTP require CUDA with BF16 support. ITP runs on CPU. The training implementation uses eager PyTorch. Initialisation order, CUDA kernels and hardware can affect refitted scores. Use the supplied weights for numerical verification of the published results. This training command covers the final model only.

For a short pipeline check, add `--smoke --seeds 42` to the training command, with a separate empty directory. It uses a subset of the training arrays and one update per module. Evaluate that directory with `--seeds 42`. Its scores have no scientific interpretation.

## Load a forecast

Run from the repository root. The example uses synthetic tensors. A batch must contain windows from one participant at one horizon.

```python
import sys
import torch

sys.path.insert(0, "models/MTAGF-Net")
from src.forecast import Forecast

model = Forecast(patient="540", horizon=60, seed=42)
last = torch.tensor([125., 140.])
history = (torch.zeros(2, 48, 5), torch.zeros(2, 288, 3), torch.zeros(2, 72, 3))
cp = (torch.zeros(2, 67), torch.zeros(2, 33), torch.zeros(2, 33))
trajectory = torch.zeros(2, 215)
with torch.no_grad():
    y = model(last, history, cp, trajectory)
    personal = Forecast("540", 60, 42, "MTAGF-Net-P")(last, personal=history)
```

The inputs are the last observed glucose in mg/dL, the three normalized personal histories in glucose, insulin and meal order, the corresponding three CPFN feature arrays and the unstandardized trajectory features in the paper’s order. The loader applies the stored training means and scales for the extension and trajectories. It selects the correct target step, restores increments and combines the four predictions in mg/dL. A person-specific forecast cannot be loaded for an unseen identifier.

For local replay of the main model, we used CPU float32 inputs in the original window order, `torch.set_num_threads(1)`, `torch.set_float32_matmul_precision("high")`, `torch.no_grad()` and `replay=True` on the forward call. This runs the personal encoder with CUDA mixed precision in batches of 1,024 and the extension on CUDA. The other branches run on CPU. The default CPU mode is suitable for loading and inspection. Floating point results can depend on hardware, precision and batch size. Personal inference masks use the CPU reference.

## Test RMSE in mg/dL

| Model | Horizon | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|---:|
| MTAGF-Net | 30 min | 17.430 | 17.516 | 17.457 | 17.467 |
| MTAGF-Net | 60 min | 29.182 | 29.360 | 29.312 | 29.285 |
| MTAGF-Net-P | 30 min | 18.553 | 18.480 | 18.679 | 18.571 |
| MTAGF-Net-P | 60 min | 30.977 | 30.910 | 31.113 | 31.000 |

[Data access and checks](../../README.md#data-index) · [Ablations](../ablations/) · [Source code](src/forecast.py)
