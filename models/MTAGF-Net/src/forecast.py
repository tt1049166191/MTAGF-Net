"""Load the main model or a paper variant using prepared input features."""
import csv
import json
from pathlib import Path

import torch
from torch import nn

from .cpfn import CPFN
from .personal import Personal
from .extension import Extension
from .trajectory import itp, PCTP

MAIN = Path(__file__).resolve().parents[1]
ROOT = MAIN.parents[1]
MODELS = MAIN.parent


def folder_for(name):
    if name in ("Full", "MTAGF-Net", "MTAGF-Net-P", "L_fp32"):
        return MAIN
    with (MODELS / "ablations" / "variants.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["variant"] == name:
                return ROOT / row["path"]
    raise KeyError(name)


def build(module, config):
    p, cp, m, t = config["branches"]
    change = config.get("intervention", "")
    if module == "personal":
        return Personal(p, change)
    if module == "extension":
        return Extension(p if p.startswith("H_") else "H_repeat")
    if module == "CPFN":
        return CPFN(cp, change)
    if module == "ITP":
        return itp(m)
    if module == "PCTP":
        return PCTP(t, 11 if t == "Hold_P" else 12)
    raise ValueError(module)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def standardize(x, center, scale):
    return ((x - center) / scale).clamp(-8., 8.).float()


def recent(g, i, m):
    x = g[:, -24:]
    return torch.stack([x[..., 0] - x[:, -1:, 0], x[..., 3], x[..., 4],
                        i[:, -24:, 0], m[:, -24:, 0]], 1)


class Forecast(nn.Module):
    """A trained forecast for one participant, horizon and seed. Inputs are batched."""
    def __init__(self, patient, horizon, seed=42, name="MTAGF-Net", fitted=None):
        super().__init__()
        folder = folder_for(name)
        cfg = json.loads((folder / "src/config.json").read_text(encoding="utf8"))
        if name == "L_fp32":
            cfg["intervention"] = "L_fp32"
        if str(horizon) not in cfg["weights"] or seed not in (42, 43, 44):
            raise ValueError("Unsupported horizon or training seed")
        self.horizon = horizon
        self.coefficients = cfg["weights"][str(horizon)] if name != "MTAGF-Net-P" else [1., 0., 0., 0.]
        self.modalities = name.split("_")[-1] if name.startswith("Inputs_") else "GIM"
        if str(patient) not in json.loads((MAIN / "src/config.json").read_text(encoding="utf8"))["participants"]:
            raise ValueError("Unknown participant")
        with (folder / "weights" / f"seed_{seed}" / "index.csv").open(encoding="utf8", newline="") as f:
            index = list(csv.DictReader(f))
        if fitted is not None and name not in ("MTAGF-Net", "MTAGF-Net-P"):
            raise ValueError("Local training supports the final model and its personal branch")
        self.parts = nn.ModuleDict()
        for part, w in zip(["personal", "extension", "CPFN", "ITP", "PCTP"],
                           [self.coefficients[0], *self.coefficients]):
            if not w or (part == "extension" and horizon == 30):
                continue
            matches = [r for r in index if r["module"] == part and r["patient"] in ("", str(patient))
                       and (part != "CPFN" or int(r["horizon_min"]) == horizon)]
            if len(matches) != 1:
                raise ValueError(f"{len(matches)} files found for {part} in {name}")
            path = (ROOT / matches[0]["path"]).resolve()
            if not path.is_relative_to(MODELS):
                raise ValueError("Unexpected checkpoint path")
            if fitted is not None:
                path = Path(fitted) / path.relative_to(MAIN / "weights")
            payload = load_checkpoint(path)
            model = build(part, cfg)
            model.load_state_dict(payload["weights"], strict=True)
            self.parts[part] = model
            for k in ("center", "scale"):
                if k in payload:
                    self.register_buffer(part + "_" + k, payload[k])
            if part == "PCTP":
                self.identity = None
                if "patients" in payload and cfg.get("intervention") != "mean_ID" and cfg["branches"][3] != "Hold_P":
                    self.identity = payload["patients"].index(str(patient))
        self.eval()

    def forward(self, last, personal=None, cpfn=None, trajectory=None, coefficients=None, replay=False):
        """last and return value are in mg/dL. See README for prepared historical inputs."""
        w = self.coefficients if coefficients is None else coefficients
        if len(w) != 4 or min(w) < 0 or abs(sum(w) - 1.) > 1e-6:
            raise ValueError("Expected four non-negative weights summing to one")
        values = {}
        if "personal" in self.parts:
            g, i, m = personal
            if "I" not in self.modalities:
                i = i.clone()
                i[..., 0] = 0.
            if "M" not in self.modalities:
                m = m.clone()
                m[..., 0] = 0.
            if replay and self.parts["personal"].core.intervention.startswith("L_"):
                raise ValueError("Personal inference masks use the precision-matched CPU reference")
            if replay:
                # Match the original stage-one batch size and mixed precision on CUDA.
                if last.is_cuda or self.parts["personal"].training:
                    raise ValueError("Replay expects CPU inputs and an evaluation model")
                core = self.parts["personal"].cuda()
                batches = []
                try:
                    for start in range(0, len(last), 1024):
                        sl = slice(start, start + 1024)
                        with torch.autocast("cuda"):
                            batches.append(core(g[sl].cuda(), i[sl].cuda(), m[sl].cuda(), last[sl].cuda()))
                    short, z = (torch.cat(xs).cpu() for xs in zip(*batches))
                    # The original context appended these two values on the CPU.
                    z = torch.cat((z[:, :64], (last[:, None]-130.) / 60.,
                                   (short[:, None]-last[:, None]) / 40.), 1)
                finally:
                    core.cpu()
            else:
                short, z = self.parts["personal"](g, i, m, last)
            values[0] = short
            if self.horizon == 60:
                z = standardize(z, self.extension_center, self.extension_scale)
                inputs = (z, recent(g, i, m), last, short)
                if replay:
                    extension = self.parts["extension"].cuda()
                    try:
                        values[0] = extension(*(v.cuda() for v in inputs))[:, -1].cpu()
                    finally:
                        extension.cpu()
                else:
                    values[0] = self.parts["extension"](*inputs)[:, -1]
        if "CPFN" in self.parts:
            inputs = [v if k in self.modalities else torch.zeros_like(v) for k, v in zip("GIM", cpfn)]
            values[1] = self.parts["CPFN"](*inputs, last)
        if self.modalities != "GIM" and trajectory is not None:
            trajectory = trajectory.clone()
            if "I" not in self.modalities:
                trajectory[:, 113:127] = 0
                trajectory[:, 141:161] = 0
            if "M" not in self.modalities:
                trajectory[:, 127:141] = 0
                trajectory[:, 161:173] = 0
        for j, part in [(2, "ITP"), (3, "PCTP")]:
            if part not in self.parts:
                continue
            center, scale = getattr(self, part + "_center"), getattr(self, part + "_scale")
            x = standardize(trajectory[:, :center.numel()], center, scale)
            if part == "PCTP":
                ix = None if self.identity is None else torch.full_like(last, self.identity, dtype=torch.long)
                y = self.parts[part](x, ix)
            else:
                y = self.parts[part](x)
            step = self.horizon // (30 if y.shape[1] == 2 else 5) - 1
            values[j] = last + 30. * y[:, step]
        return sum(values[j].double() * weight for j, weight in enumerate(w) if weight)


def blend_weights(horizon, w=.4, beta=None, q=.4):
    """Convert the three stage weights to the four final coefficients."""
    if horizon not in (30, 60):
        raise ValueError(horizon)
    if beta is None:
        beta = {30: .21787296449832816, 60: .31010504829784896}[horizon]
    if not all(0 <= v <= 1 for v in (w, beta, q)):
        raise ValueError("Weights must be between zero and one")
    return [(1-q)*(1-beta)*w, (1-q)*(1-beta)*(1-w), (1-q)*beta, q]
