import numpy as np


def svr_features(x):
    steps = [1, 3, 6, 12, 24, 48]
    delta = x[:, -1:, 0] - x[:, -13:-1, 0]
    averaged = np.concatenate([x[:, -n:, :7].mean(1) for n in steps], axis=-1)
    return np.ascontiguousarray(np.column_stack([x[:, -1, :], delta, averaged]), dtype=np.float64)

def fit(x, current, target, fit_indices, validation_indices):
    """Select hyperparameters on the chronological tail, then refit on training data only."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    features = svr_features(x)
    outcome = (np.asarray(target, dtype=float) - current) / 30.
    if outcome.ndim != 1 or len(outcome) != len(features):
        raise ValueError("Expected one endpoint per training window")
    if np.max(fit_indices) >= np.min(validation_indices):
        raise ValueError("Fitting windows must precede validation windows")
    def model(c, eps):
        return make_pipeline(StandardScaler(), SVR(C=c, epsilon=eps, cache_size=256))
    def score(params):
        reg = model(*params).fit(features[fit_indices], outcome[fit_indices])
        errors = reg.predict(features[validation_indices]) - outcome[validation_indices]
        return np.sqrt(np.mean(errors**2))
    best = min([(1., .08), (4., .08), (16., .08), (4., .16)], key=score)
    return model(*best).fit(features, outcome)


def predict(regressor, x, current):
    return current + 30. * regressor.predict(svr_features(x))
