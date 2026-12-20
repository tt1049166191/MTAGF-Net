"""Validate the paper aggregates, three training seeds, and shared checkpoint references."""
import csv
import json
from math import isclose
from statistics import mean, stdev
from collections import defaultdict
from pathlib import Path

from verify_weights import ROOT, INDEX, read_inventory


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def equal(v, expected):
    if not isclose(float(v), float(expected), rel_tol=0., abs_tol=1e-7):
        raise ValueError(f"{v} differs from {expected}")


def check_directions():
    ids = {"none": "L_restore_both", "I_G": "L_restore_M_G", "M_G": "L_restore_I_G"}
    for edge in ["G_I", "G_M", "I_M", "M_I"]:
        ids[edge] = "L_six_minus_" + edge
    scores = read(INDEX / "table10_directions.csv")
    refs = {(r["experiment"], r["horizon_min"], r["seed"]): r
            for r in read(INDEX / "experiments.csv") if r["table_or_section"] == "10"}
    expected = {(name, h, s) for name in ids.values() for h in ("30", "60") for s in ("42", "43", "44")}
    assert set(refs) == expected and len(scores) == 42
    counts = {"30": "30824", "60": "30341"}
    for r in scores:
        h = r["horizon_min"]
        key = (r["experiment"], h, r["seed"])
        expected.remove(key)
        assert r["experiment"] == ids[r["omitted"]]
        assert r["N60"] == "311638" and r["test_windows"] == counts[h]
        equal(r["rmse_mg_dl"], refs[key]["rmse_mg_dl"])
        folder = ROOT / refs[key]["directory"]
        cfg = json.loads((folder / "src/config.json").read_text(encoding="utf8"))
        assert cfg["id"] == r["experiment"]
        assert cfg["branches"][1:] == ["CP_single", "M2", "P_mid50"]
    assert not expected and len(read(INDEX / "training_schedule.csv")) == 117
    for row in read(INDEX / "paper_map.csv"):
        assert (ROOT / row["path"]).exists(), row
    print("Verified Table 10 directions, all 42 scores and manuscript index paths.")


def main():
    check_directions()
    for data, summary, fields, columns in [
        ("overall_by_seed", "overall_summary", ("model","horizon_min"), ("rmse","mae","mard_pct")),
        ("ablation_by_seed", "chapter_results", ("arm","horizon"), ("rmse","mae"))]:
        key = lambda row: tuple(row[k] for k in fields)
        groups = defaultdict(list)
        for row in read(INDEX / (data + ".csv")):
            groups[key(row)].append(row)
        rows = read(INDEX / (summary + ".csv"))
        assert len(groups) == len(rows) == len({key(r) for r in rows})
        for row in rows:
            vals = groups[key(row)]
            assert sorted(r["seed"] for r in vals) == ["42", "43", "44"]
            for col in columns:
                x = [float(r[col]) for r in vals]
                if col in row:
                    equal(mean(x), row[col])
                else:
                    equal(mean(x), row[col + "_mean"])
                    equal(stdev(x), row[col + "_seed_sd"])
        print(f"Checked {len(rows)} model-horizon rows in {summary}.csv")
    lookup = {row["path"]:row for row in read_inventory()}
    paths = set()
    for mod in ["MTAGF-Net"] + [r["path"][7:] for r in read(ROOT/"models/ablations/variants.csv")]:
        folder = ROOT/"models"/mod
        cfg = json.loads((folder/"src/config.json").read_text(encoding="utf8"))
        for weights in cfg["weights"].values():
            equal(sum(weights), 1)
        for seed in [42,43,44]:
            rows = read(folder/f"weights/seed_{seed}/index.csv")
            assert rows and len(rows) == len({r["path"] for r in rows})
            for row in rows:
                assert row["seed"] == str(seed) and lookup[row["path"]] == row
                paths.add(row["path"])
    assert paths == {p for p in lookup if lookup[p]["module"]}
    print("Verified all per-seed references against the unique checkpoint inventory.")


if __name__ == "__main__":
    main()
