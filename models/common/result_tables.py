"""Check or regenerate model results.csv files from the published Mask30 summaries."""
import argparse
import csv
import io
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "models/common/index"
FIXED = {"RBF-SVR", "Persistence"}
HEAD = {"H_local", "H_global", "H_last", "H_end"}
ERRORS = ["rmse_mg_dl", "mae_mg_dl", "mard_pct"]
CLINICAL = ["clarke_AB_pct", "predicted_tir_pct", "tir_bias_pp"]
RATES = [side + "_" + field for side in ("low", "high") for field in
         ("detection_pct", "warning_pct", "median_lead_min", "unmatched_per_day")]
FIELDS = (["experiment", "horizon_min", "scope", "statistic", "seed", "patient_id"]
          + ERRORS + ["active_parameters", "windows"] + CLINICAL + RATES)


def read(stem):
    with (INDEX / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(actual, expected):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"Metric mismatch: {actual} vs {expected}")


def make_table(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def collect():
    cat = read("result_catalogue")
    assert len(cat) == len(set(m["experiment"] for m in cat)) == 103
    assert Counter(r["role"] for r in cat)["Ablation"] == 76
    windows = {(r["patient"], r["horizon_min"]): int(r["test_windows"]) for r in read("patient_windows")}
    refs = {(r["experiment"], r["horizon_min"], r["seed"]): r for r in read("experiments")}
    patient = defaultdict(list)
    for r in read("patient_seed_metrics"):
        patient[r["experiment"], r["horizon_min"], r["seed"]].append(r)
    scores = defaultdict(list)
    for r in read("all_seeds"):
        scores[r["experiment"], r["horizon_min"]].append(r)
    assert len(patient) == 598 and len(scores) == 202 and len(refs) == 606
    best_rows = read("patient_rmse")
    baselines = [m["experiment"] for m in cat if m["role"] == "Baseline"]
    assert len(baselines) == 13 and len(best_rows) == len(windows) == 24
    assert {(r["patient_id"], r["horizon_min"]) for r in best_rows} == set(windows)
    individual = defaultdict(list)
    for group in patient.values():
        for r in group:
            individual[r["experiment"], r["horizon_min"], r["patient_id"]].append(float(r["rmse_mg_dl"]))
    for row in best_rows:
        h, pid = row["horizon_min"], row["patient_id"]
        best = min(baselines, key=lambda name: mean(individual[name, h, pid]))
        assert row["best_baseline"] == best
        for name, metric in ((best, "baseline"), ("MTAGF-Net-P", "personal"), ("MTAGF-Net", "full")):
            check(mean(individual[name, h, pid]), row[metric + "_rmse_mg_dl"])
        check(float(row["baseline_rmse_mg_dl"]) - float(row["full_rmse_mg_dl"]), row["reduction_mg_dl"])
    directories = defaultdict(list)
    summaries = []
    for item in cat:
        key = item["experiment"]
        folder = (ROOT / item["directory"]).resolve()
        assert folder.is_relative_to(ROOT / "models") and (folder / "src").is_dir()
        fixed = key in FIXED
        data = directories[folder]
        detail = []
        for h in (["60"] if key in HEAD else ["30", "60"]):
            group = sorted(scores.pop((key, h)), key=lambda row: row["seed"])
            assert [r["seed"] for r in group] == ([""] if fixed else ["42", "43", "44"])
            for row in group:
                seed = row["seed"]
                for refseed in (["42", "43", "44"] if fixed else [seed]):
                    ref = refs.pop((key, h, refseed))
                    assert ref["directory"] == item["directory"]
                    assert ref["table_or_section"] == item["table_or_section"]
                    check(ref["rmse_mg_dl"], row["rmse_mg_dl"])
                data.append(dict(row, scope="cohort", statistic="deterministic" if fixed else "run"))
                people = patient.pop((key, h, seed))
                assert len(people) == len(set(p["patient_id"] for p in people)) == 12
                assert sum(int(p["windows"]) for p in people) == int(row["windows"])
                for p in people:
                    assert int(p["windows"]) == windows[p["patient_id"], h]
                    detail.append(dict(p, scope="patient", statistic="deterministic" if fixed else "run",
                                       active_parameters=row["active_parameters"]))
                for k in ERRORS + CLINICAL:
                    check(mean(float(p[k]) for p in people), row[k])
                for side in ("low_", "high_"):
                    for k in ("detected", "events", "eligible", "warned", "unmatched"):
                        check(sum(int(p[side+k]) for p in people), row[side+k])
                    for name, num, den in (("detection", "detected", "events"), ("warning", "warned", "eligible")):
                        check(100 * int(row[side+num]) / int(row[side+den]), row[side+name+"_pct"])
            header = dict(experiment=key, horizon_min=h, scope="cohort",
                          active_parameters=group[0]["active_parameters"], windows=group[0]["windows"])
            summary = dict(experiment=key, horizon_min=h, runs=len(group), **{f:header[f] for f in ("windows","active_parameters")})
            for name, func in (("mean", mean), ("sd", stdev)):
                values = {}
                for col in ERRORS + CLINICAL + RATES:
                    valid = [float(r[col]) for r in group if r[col] != ""]
                    value = func(valid) if len(valid) == len(group) and (name == "mean" or not fixed) else ""
                    values[col] = value
                    summary[col+"_"+name] = value
                if not fixed:
                    data.append(dict(header, statistic=name, **values))
            summaries.append(summary)
        data.extend(detail)
    assert not patient and not scores and not refs and len(directories) == 102
    for path, rows in directories.items():
        yield path / "results.csv", make_table(rows)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(summaries[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summaries)
    yield INDEX / "result_summary.csv", stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the result summaries from the checked inputs.")
    args = parser.parse_args()
    files = list(collect())
    for file, text in files:
        if args.write:
            file.write_text(text, encoding="utf-8", newline="")
        elif file.read_text(encoding="utf-8-sig") != text:
            raise ValueError(f"Unexpected file contents: {file.relative_to(ROOT)}")
    print(f"Verified all 598 evaluation rows and 7,176 patient summaries for {len(files)-1} model directories.")


if __name__ == "__main__":
    main()
