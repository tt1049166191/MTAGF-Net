"""Repair auxiliary five-minute targets without changing inputs or endpoints."""

import numpy as np

MINUTE = 60_000_000_000
NAT = np.iinfo(np.int64).min
ENDPOINTS = (5, 11)


def rebuild(times, values, anchors, original):
    """Retain 30/60-minute labels; rebuild the other slots at 5*(j+1) min.

    Matching, tie-breaking, segmentation and duplicate-target exclusion retain
    the archived corpus rules. Only the auxiliary nominal lead is corrected.
    """
    times = np.asarray(times, dtype=np.int64)
    anchors = np.asarray(anchors, dtype=np.int64)
    assert np.all(np.diff(times) > 0) and np.all(np.diff(anchors) > 0)
    origin = np.searchsorted(times, anchors)
    np.testing.assert_array_equal(times[origin], anchors)
    segments = np.r_[0, np.cumsum(np.diff(times) > 30 * MINUTE)]
    y = np.zeros_like(original['y'])
    mask = np.zeros_like(original['mask'])
    target_ns = np.full_like(original['target_ns'], NAT)
    for j in ENDPOINTS:
        y[:, j] = original['y'][:, j]
        mask[:, j] = original['mask'][:, j]
        target_ns[:, j] = original['target_ns'][:, j]
    for j in range(12):
        if j in ENDPOINTS:
            continue
        nominal = anchors + 5 * (j + 1) * MINUTE
        right = np.searchsorted(times, nominal, side='left')
        left = np.clip(right - 1, 0, len(times) - 1)
        right = np.clip(right, 0, len(times) - 1)
        pick = np.where(abs(times[left] - nominal) <= abs(times[right] - nominal), left, right)
        matched = times[pick]
        take = (abs(matched - nominal) <= 2.5 * MINUTE)
        take &= (matched > anchors) & (segments[pick] == segments[origin])
        take &= ~((target_ns == matched[:, None]) & mask).any(axis=1)
        y[take, j] = values[pick[take]]
        target_ns[take, j] = matched[take]
        mask[take, j] = True
    return dict(y=y, mask=mask, target_ns=target_ns)


def audit(times, values, anchors, labels):
    records = []
    for j in range(12):
        use = labels['mask'][:, j]
        target = labels['target_ns'][use, j]
        lead = (target - anchors[use]) / MINUTE
        assert np.all(abs(lead - 5 * (j + 1)) <= 2.5)
        assert np.all(target > anchors[use])
        index = np.searchsorted(times, target)
        np.testing.assert_array_equal(times[index], target)
        np.testing.assert_array_equal(values[index].astype(labels['y'].dtype), labels['y'][use, j])
        records.append(dict(column=j + 1, nominal_min=5 * (j + 1), n=int(use.sum()),
                            actual_min_median_max=np.quantile(lead, [0, .5, 1]).tolist() if len(lead) else None))
    return records
