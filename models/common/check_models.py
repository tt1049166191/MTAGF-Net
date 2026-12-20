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
import json
from src.forecast import Forecast, blend_weights, build as component_model, ROOT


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


def baseline_inputs(experiment, horizon):
    batch = 2

    def x(*dims):
        return torch.randn(batch, *dims)

    last = 130. + x()
    if experiment == "Patch Transformer":
        inputs = (x(48, 5), x(288, 3), x(72, 3), last)
    elif experiment == "ACDL":
        inputs = (x(7, 4), x(60, 2), x(48, 2), last)
    elif experiment in {"DRNN", "DRTF", "LSTM", "TCN"}:
        inputs = (x(48, 13),)
    else:
        inputs = (x(48, 14), torch.full((batch,), 1. + horizon / 240.))
    return baseline(experiment).build(horizon), inputs, (batch,)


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


def check_main(entries, verify):
    fixtures = {}
    tested = set()
    for row in entries:
        if not row["module"]:
            continue
        path = ROOT / row["path"]
        component = row["module"]
        folder = path.parents[4 if component == "CPFN" else 3]
        key = (folder, component)
        if key not in fixtures:
            config = json.loads((folder / "src/config.json").read_text(encoding="utf8"))
            model = component_model(component, config).eval()
            fixtures[key] = model
        model = fixtures[key]
        if verify:
            payload = torch.load(check_file(row), map_location="cpu", weights_only=True)
            if not set(payload) <= {"weights", "scale", "center", "patients"}:
                raise ValueError("Unexpected checkpoint fields")
            model.load_state_dict(payload["weights"], strict=True)
            if component in ("extension", "ITP", "PCTP"):
                if not torch.isfinite(payload["center"]).all() or not (payload["scale"] > 0).all():
                    raise ValueError(f"Invalid standardization in {path}")
        elif key in tested:
            continue
        tested.add(key)
        def x(*dims):
            return torch.randn(2, *dims)
        if component == "personal":
            y, context = model(x(48,5), x(288,3), x(72,3), x())
            assert context.shape == (2,66)
        if component == "extension":
            y = model(x(66), x(5,24), x(), x())
        if component == "CPFN":
            y = model(x(67), x(33), x(33), x())
        if component == "ITP":
            y = model(x(model[0].in_features))
        if component == "PCTP":
            size = model.readout[0].in_features - (8 if hasattr(model, "person") else 0)
            y = model(x(size), torch.arange(2))
        if len(y) != 2 or not torch.isfinite(y).all():
            raise ValueError(f"Bad output for {path}")
    print(f"Checked {len(fixtures)} component configurations.")
    if verify:
        last = torch.tensor([122., 145.])
        for row in read("chapter_results.csv"):
            name, horizon = row["arm"], int(row["horizon"])
            model = Forecast("540", horizon, 42, name)
            if sum(p.numel() for p in model.parameters()) != int(row["active"]):
                raise ValueError(f"Parameter mismatch for {name}, {horizon}")
            y = model(last, (x(48,5), x(288,3), x(72,3)), (x(67), x(33), x(33)), x(215))
            if y.shape != last.shape or not torch.isfinite(y).all():
                raise ValueError(f"Invalid system output for {name}")
        print("Checked assembled forecasts and active parameter counts.")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="Load and test every indexed checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    entries = read_inventory()
    check_non_neural()
    config = json.loads((MODELS / "MTAGF-Net/src/config.json").read_text(encoding="utf8"))
    for h in (30, 60):
        np.testing.assert_allclose(blend_weights(h), config["weights"][str(h)], rtol=0, atol=1e-12)
    counts = {}
    for row in entries:
        if row["module"]:
            continue
        key = (row["experiment"], int(row["horizon_min"]))
        if not args.weights and key in counts:
            continue
        model, inputs, shape = baseline_inputs(*key)
        counts[key] = sum(p.numel() for p in model.parameters())
        if args.weights:
            payload = torch.load(check_file(row), map_location="cpu", weights_only=True, mmap=True)
            state = next(payload[k] for k in ("model_state","state","weights") if k in payload)
            model.load_state_dict(state, strict=True)
            del state, payload
        y = model.eval()(*inputs)
        if tuple(y.shape) != shape or not torch.isfinite(y).all():
            raise ValueError(f"Invalid baseline output {key}")
    for row in read("network_parameters.csv"):
        if row["network_parameters"] and not row["model"].startswith("MTAGF-Net"):
            assert counts[row["model"], int(row["horizon_min"])] == int(row["network_parameters"])
    check_main(entries, args.weights)
    seen = set()
    for r in read("table10_directions.csv"):
        name = r["experiment"]
        if name in seen:
            continue
        seen.add(name)
        model = Forecast("540", 60, 42, name)
        actual = {"_".join(e) for e in model.parts["personal"].core.edges}
        expected = {"G_I", "G_M", "I_G", "I_M", "M_G", "M_I"} - {r["omitted"]}
        assert actual == expected, (name, actual)
        assert sum(p.numel() for p in model.parameters()) == int(r["N60"])
    print("Verified directed edges and parameter counts in all seven Table 10 configurations.")
    if args.weights:
        print(f"Loaded and tested all {len(entries):,} checkpoints.")


if __name__ == "__main__":
    main()
