"""Recompute cohort statistics from the per-seed files using only Python 3.10+."""
from collections import defaultdict
import csv
from math import isclose
from pathlib import Path
from statistics import mean, stdev

INDEX = Path(__file__).resolve().parent / "index"
SEEDS = (42, 43, 44)


def read(filename):
    with (INDEX / filename).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def check(x, y, key):
    if not isclose(float(x), float(y), abs_tol=1e-8, rel_tol=0):
        raise ValueError(f"{key}: {x} != {y}")


def main():
    windows = read("ohiot1dm.csv")
    check(len({(r["patient"], r["horizon_min"]) for r in windows}), 24, "window index")
    for h, n_train, n_test in [("30", 127775, 30824), ("60", 125972, 30341)]:
        block = [r for r in windows if r["horizon_min"] == h]
        check(len(block), 12, h)
        check(sum(int(r["train_windows"]) for r in block), n_train, h)
        check(sum(int(r["test_windows"]) for r in block), n_test, h)

    results = read("experiments.csv")
    scores = {}
    for r in results:
        key = (r["experiment"], r["horizon_min"], int(r["seed"]))
        v = float(r["rmse_mg_dl"])
        check(scores.setdefault(key, v), v, key)
    check(len(results), 237, "listed experiments")
    check(len(scores), 225, "unique experiment/horizon/seed combinations")

    data = defaultdict(dict)
    for r in read("overall_by_seed.csv"):
        key = r["model"], r["horizon_min"]
        seed = int(r["seed"])
        if seed in data[key]:
            raise ValueError(f"Duplicate seed for {key}")
        data[key][seed] = r
        check(r["rmse"], scores[(*key, seed)], key)
    summary = read("overall_summary.csv")
    check(len(summary), 30, "Table 3")
    for r in summary:
        key = r["model"], r["horizon_min"]
        if sorted(data[key]) != list(SEEDS):
            raise ValueError(f"Missing seed for {key}")
        for metric in ("rmse", "mae", "mard_pct"):
            v = [float(data[key][s][metric]) for s in SEEDS]
            check(mean(v), r[metric + "_mean"], key)
            check(stdev(v), r[metric + "_seed_sd"], key)
        if key[0] == "MTAGF-Net":
            print(f"{key[1]} min   RMSE {float(r['rmse_mean']):.3f} +/- {float(r['rmse_seed_sd']):.3f} mg/dL")

    for filename, count in [("chapter_results.csv", 45), ("trajectory_weights.csv", 18)]:
        records = read(filename)
        check(len(records), count, filename)
        for r in records:
            h = r["horizon_min"]
            if "comparison" in r:
                name = r["comparison"]
            else:
                pct = round(float(r["weight"]) * 100)
                name = {0: "pctm", 35: "MTAGF-Net"}.get(pct, f"blend{pct}")
            v = [scores[name, h, s] for s in SEEDS]
            for seed, value in zip(SEEDS, v):
                check(value, r[f"rmse_{seed}"], name)
            check(mean(v), r["rmse"], name)
            check(stdev(v), r.get("sd", r.get("seed_sd")), name)
            full = mean(scores["MTAGF-Net", h, s] for s in SEEDS)
            check(mean(v) - full, r.get("delta", r.get("delta_vs_035")), name)
    print("Validated window counts and three-seed summaries for Tables 3, 5 and 6.")


if __name__ == "__main__":
    main()
