import numpy as np

HISTORY, CHANNELS = 48, 13


def aligned(g, insulin, meal):
    # Repeat the train-scaled exposure summaries on all historical ticks.
    lengths = ((insulin, (36, 72, 288)), (meal, (24, 48, 72)))
    exposures = np.stack([v[:, -n:, 0].mean(1) for v, lags in lengths for n in lags], axis=-1)
    assert g.shape[1:] == (HISTORY, 5) and insulin.shape[1] >= 288 and meal.shape[1] >= 72
    values = np.concatenate([g, insulin[:, -HISTORY:, :1], meal[:, -HISTORY:, :1],
                             np.broadcast_to(exposures[:, None], (len(g), HISTORY, 6))], axis=-1)
    assert values.shape[-1] == CHANNELS and np.isfinite(values).all()
    return np.ascontiguousarray(values, dtype=np.float32)
