"""Reproduce the two-stage calibration of the three-stage fusion rule.

The released model uses the final-architecture calibration. The earlier
development result is included for comparison. Both calculations use aggregate
error cross-products and leave the model files unchanged.
"""
from itertools import combinations, product
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HORIZONS = (30, 60)


def initial(moments):
    """Fit shares for the mean of both points, ITP and PCTP on the simplex."""
    average = np.array([[.5, .5, 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
    gram = average @ moments @ average.T
    if not np.allclose(gram, gram.T) or np.linalg.eigvalsh(gram).min() <= 0:
        raise ValueError("Expected a positive definite calibration Gram matrix")
    candidates = []
    # The minimum can lie on a boundary where one or two predictors have zero share.
    for n in range(1, 4):
        for subset in combinations(range(3), n):
            coeffs = np.linalg.solve(gram[np.ix_(subset, subset)], np.ones(n))
            coeffs /= coeffs.sum()
            if coeffs.min() >= 0:
                shares = np.zeros(3)
                shares[list(subset)] = coeffs
                candidates.append(shares)
    shares = min(candidates, key=lambda c: c @ gram @ c)
    r, mu, nu = shares
    if r + mu <= 0:
        raise ValueError("ITP's second-stage share is undefined with PCTP alone")
    return shares, mu / (r + mu), shares @ gram @ shares


def coefficients(w, beta, q):
    return np.array([(1-q)*(1-beta)*w, (1-q)*(1-beta)*(1-w), (1-q)*beta, q])


def fit(matrices):
    initial_fit = {h: initial(matrices[h]) for h in HORIZONS}

    def objective(pair):
        total = 0.
        for h in HORIZONS:
            _, beta, baseline = initial_fit[h]
            a = coefficients(pair[0], beta, pair[1])
            total += (a @ matrices[h] @ a) / baseline
        return total

    # 21 x 21 combinations including 0 and 1, with a common pair for both horizons.
    w, q = min(product(np.arange(21)/20, repeat=2), key=objective)
    return w, q, initial_fit


def main():
    data = json.loads((HERE / "calibration_moments.json").read_text(encoding="utf8"))
    model = HERE.parents[1] / "MTAGF-Net/src/config.json"
    cfg = json.loads(model.read_text(encoding="utf8"))
    with (HERE / "recalibration.csv").open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    if len(records) != 4:
        raise ValueError("Expected two calibration runs at each of two horizons")
    for source in ("development", "final_architecture"):
        matrices = {h: np.asarray(data[source][str(h)]) for h in HORIZONS}
        w, q, fits = fit(matrices)
        for h, (shares, beta, mse) in fits.items():
            row, = [r for r in records if r["source"] == source and int(r["horizon_min"]) == h]
            expected = [float(row[k]) for k in ("w", "q", "beta", "r", "mu", "nu", "initial_mse")]
            np.testing.assert_allclose([w, q, beta, *shares, mse], expected, rtol=0, atol=1e-9)
            if source == "final_architecture":
                with (HERE.parents[1] / "common/index/overall_summary.csv").open(encoding="utf-8-sig", newline="") as summary:
                    result, = [r for r in csv.DictReader(summary)
                               if r["model"] == "MTAGF-Net" and int(r["horizon_min"]) == h]
                np.testing.assert_allclose(float(result["rmse_mean"]), float(row["test_rmse"]), rtol=0, atol=1e-9)
                params = cfg["fusion"]
                np.testing.assert_allclose([w, q, beta], [params["w"], params["q"], params[f"beta_{h}"]],
                                           atol=1e-10, rtol=0)
                np.testing.assert_allclose(coefficients(w, beta, q), cfg["weights"][str(h)],
                                           atol=1e-10, rtol=0)
            print(f"{source} {h} min  w={w:.2f}  q={q:.2f}  beta={beta:.9f}")


if __name__ == "__main__":
    main()
