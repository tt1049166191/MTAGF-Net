import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def output_layer(size, count=12):
    m = nn.Linear(size,count)
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
    return m


def predictor(inputs,width,outputs=12):
    return nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),nn.Dropout(.15),
                         nn.Linear(width,width//2),nn.SiLU(),output_layer(width//2,outputs))


def predictors(inputs, base, companion, h, method):
    x = [np.ones(len(base))]
    if method in ('horizon_weight', 'context_weight'):
        x.append(np.full(len(base), -1. if h == 30 else 1.))
    if method == 'context_weight':
        g = inputs['G'][:, -12:, :]
        freshness = g[..., 3].mean(1)
        variability = np.abs(np.diff(g[..., 0], axis=1)).mean(1)
        x.extend((np.clip(2. * freshness - 1., -1., 1.),
                  np.clip(variability * 20. - .5, -1., 1.),
                  np.clip(np.abs(companion - base) / 20. - .5, -1., 1.)))
    return np.column_stack(x)

class Candidate(nn.Module):
    """Use the normalized feature vector for one of the three MAFC candidates."""
    def __init__(self, branch):
        super().__init__()
        self.head = predictor({"trajectory": 141, "event": 145, "native": 187}[branch], 96)

    def forward(self, x):
        return self.head(x)


def objective(prediction, target, mask):
    error = (prediction - target).abs()
    loss = error.square() / (1. + .2 * error)
    def reduce(indices):
        valid = mask[:, indices]
        return (loss[:, indices] * valid).sum() / valid.sum().clamp_min(1)
    return reduce([5, 11]) + .25 * reduce([i for i in range(12) if i not in (5, 11)])


def memory_adjustment(hidden, index, shift=0):
    """Return the added glucose correction in mg/dL for an authorized local memory."""
    train, center, scale, residual = index
    query = ((hidden - center) / scale).clamp(-6., 6.)
    parts = []
    for q in query.split(384):
        distance = torch.cdist(q, train).square() / train.shape[1]
        near, indices = distance.topk(48, largest=False, sorted=True)
        width = (near[:, 24:25] - near[:, :1]).clamp_min(.02)
        weights = torch.exp(-(near - near[:, :1]) / width)
        errors = residual[(indices + shift) % len(residual)]
        parts.append((weights * errors).sum(dim=1) / weights.sum(dim=1))
    return torch.cat(parts).clamp(-12., 12.) * .5


def correct(base, trajectory, event, native, adjustment, glucose, horizon, coefficients):
    """Blend the three candidate forecasts and the memory adjustment (all in mg/dL)."""
    x = predictors({"G": glucose}, base, trajectory, horizon, "context_weight")
    first = base + (x @ coefficients["zeta"]).clip(.05, .60) * (trajectory - base)
    beta = coefficients["beta"][str(horizon)]
    combined = first + np.column_stack([event - first, native - first]) @ beta
    return combined + coefficients["gamma"][str(horizon)] * adjustment
