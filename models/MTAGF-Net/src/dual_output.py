"""MTAGF-Net v59, Algorithm 1, lines 11–13. Extract two time points and blend the forecasts."""
TRAJECTORY_WEIGHT = 0.35
STEPS = {30: 5, 60: 11}  # zero-based indices on the 5-minute grid

def fuse(corrected, trajectory_value):
    return (1.0 - TRAJECTORY_WEIGHT) * corrected + TRAJECTORY_WEIGHT * trajectory_value

def forecast(c30, c60, path):
    """Use corrected points and a 12-step path in mg/dL from the same history."""
    if path.shape[-1] != 12:
        raise ValueError("Expected a 12-step glucose trajectory")
    return tuple(fuse(point, path[..., STEPS[h]]) for h, point in ((30, c30), (60, c60)))
