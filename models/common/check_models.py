"""Run synthetic CPU checks. Optionally load every neural checkpoint from the repository."""
import argparse
import csv
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import torch

from verify_weights import check_file, read_inventory

MODELS = Path(__file__).resolve().parents[1]
INDEX = MODELS / "common" / "index"
sys.path.insert(0, str(MODELS / "MTAGF-Net"))
from src.cp_gep import Evidence
from src.extension import Extension, StateOnlyHead
from src.mafc import Candidate
from src.pctm import Trajectory
from src.personal import Personal


def read(name):
    with (INDEX / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def baseline(name):
    path = MODELS / "baselines" / name.replace(" ", "") / "src" / "model.py"
    spec = spec_from_file_location("baseline_" + name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(experiment, component, horizon):
    batch = 2

    def x(*dims):
        return torch.randn(batch, *dims)

    last = 130. + x()
    if component == "personal" or experiment == "Patch Transformer":
        inputs = (x(48, 5), x(288, 3), x(72, 3), last)
        if component:
            return Personal("full" if experiment == "MTAGF-Net" else experiment), inputs, (batch,)
    elif component == "extension":
        model = StateOnlyHead("T00_wide_local") if experiment == "history" else Extension()
        return model, (x(98), x(5, 24), last, last + x()), (batch, 6)
    elif component == "cp_gep":
        return Evidence(), (x(67), x(33), x(33), last), (batch,)
    elif component.startswith("mafc/"):
        branch = component.split("/")[1]
        features = {"event": 145, "native": 187, "trajectory": 141}[branch]
        return Candidate(branch), (x(features),), (batch, 12)
    elif component == "pctm":
        arm = "damped_state" if experiment == "one_curve" else "mixed_state"
        return Trajectory(arm=arm), (x(21), x(16), x(76), x(28), torch.arange(batch)), (batch, 12)
    elif experiment == "ACDL":
        inputs = (x(7, 4), x(60, 2), x(48, 2), last)
    elif experiment in {"DRNN", "DRTF", "LSTM", "TCN"}:
        inputs = (x(48, 13),)
    else:
        inputs = (x(48, 14), torch.full((batch,), 1. + horizon / 240.))
    return baseline(experiment).build(horizon), inputs, (batch,)


def check_forward(model, inputs, shape):
    model.eval()
    if isinstance(model, Personal):
        pred, state = model(*inputs, return_state=True)
        if state.shape != (len(pred), 98) or not torch.isfinite(state).all():
            raise ValueError("Invalid personal state")
    else:
        pred = model(*inputs)
        if isinstance(model, Evidence):
            pred = pred[0]
    if tuple(pred.shape) != shape or not torch.isfinite(pred).all():
        raise ValueError(f"Invalid {type(model).__name__} output, expected {shape}, got {pred.shape}")


def check_non_neural():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(16, 48, 13))
    last = 130. + rng.normal(size=16)
    if not np.array_equal(baseline("Persistence").predict(last), last):
        raise ValueError("Persistence failed")
    svr = baseline("RBF-SVR")
    reg = svr.fit(x, last, last + rng.normal(size=16), np.arange(12), np.arange(12, 16))
    if not np.isfinite(svr.predict(reg, x, last)).all():
        raise ValueError("SVR failed")


def key(row):
    return row["experiment"], row["module"], int(row["horizon_min"] or 0)


def check_parameters(entries):
    counts = {}
    for k in sorted({key(r) for r in entries}):
        model, inputs, shape = build(*k)
        check_forward(model, inputs, shape)
        counts[k] = sum(p.numel() for p in model.parameters())
    core = {part: n for (name, part, h), n in counts.items()
            if name == "MTAGF-Net" and (part != "cp_gep" or h == 60)}
    totals = {"MTAGF-Net": sum(core.values()),
              "MTAGF-Net (personal only)": core["personal"] + core["extension"]}
    for row in read("network_parameters.csv"):
        name = row["model"]
        if not row["network_parameters"]:
            continue
        actual = totals[name] if name in totals else counts[name, "", int(row["horizon_min"])]
        if actual != int(row["network_parameters"]):
            raise ValueError(f"{name} has {actual} parameters, expected {row['network_parameters']}")
    print(f"Synthetic forward checks passed for {len(counts)} settings. "
          f"MTAGF-Net at 60 min: {totals['MTAGF-Net']:,} parameters.")


def check_weights(entries):
    previous = None
    for row in sorted(entries, key=key):
        path = check_file(row)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state = next(checkpoint[k] for k in ("model_state", "state", "weights") if k in checkpoint)
        if previous != key(row):
            previous = key(row)
            model, inputs, shape = build(*previous)
        model.load_state_dict(state, strict=True)
        check_forward(model, inputs, shape)
        del state, checkpoint
    print(f"Loaded and tested {len(entries):,} checkpoints from the model directories.")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="Load and test all indexed .pt files")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    entries = read_inventory()
    check_non_neural()
    check_parameters(entries)
    if args.weights:
        check_weights(entries)


if __name__ == "__main__":
    main()
