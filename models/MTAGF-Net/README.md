# MTAGF-Net

MTAGF-Net-P (P for Personal) is the patient-specific encoder plus the two-stage prediction head. It uses only the target participant’s training history. The full model combines that prediction with CPFN, ITP and PCTP. Both names use the same underlying personal checkpoints.

## Model files

| Module | Files per seed | Use |
|---|---:|---|
| [Personal encoder and readout](src/personal.py) | 12 | One per patient. Four identity paths into the two event channels, with two learned receiver coefficients. Outputs the 30-minute forecast and 66-value context. |
| [Extension](src/extension.py) | 12 | One per patient. Combines the normalized context with 24 recent history bins for the 60-minute forecast. |
| [CPFN](src/cpfn.py) | 2 | One per horizon. Six directional gates with a single readout. |
| [ITP](src/trajectory.py) | 12 | Individual trajectories from 215 historical features. Intermediate loss weight 0.25. |
| [PCTP](src/trajectory.py) | 1 | Pooled trajectories with an eight-value patient embedding. Intermediate loss weight 0.50. |

[Seed 42](weights/seed_42/index.csv) · [Seed 43](weights/seed_43/index.csv) · [Seed 44](weights/seed_44/index.csv) · [Fusion settings](src/config.json) · [ModernTCN license](src/MODERNTCN_LICENSE)

At each horizon, the point estimates use shares 0.40 and 0.60. ITP then receives a share of 0.217873 at 30 minutes or 0.310105 at 60 minutes. PCTP receives 0.40 of the final prediction. The [configuration](src/config.json) gives all four coefficients at full precision. The active counts are 304,079 and 311,637 parameters, respectively.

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
| MTAGF-Net | 30 min | 17.427 | 17.516 | 17.456 | 17.466 |
| MTAGF-Net | 60 min | 29.184 | 29.369 | 29.317 | 29.290 |
| MTAGF-Net-P | 30 min | 18.553 | 18.480 | 18.679 | 18.571 |
| MTAGF-Net-P | 60 min | 30.977 | 30.910 | 31.113 | 31.000 |

[Data access and checks](../../README.md#data-index) · [Ablations](../ablations/) · [Source code](src/forecast.py)
