import torch
from torch import nn
from torch.nn import functional as F

CHANNELS, HISTORY = 13, 48


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.sequence = nn.LSTM(CHANNELS, 128, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64),
                                     nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.readout(self.sequence(x)[0][:, -1]).squeeze(-1)


def build(horizon_min):
    if horizon_min not in (30, 60):
        raise ValueError("Expected 30 or 60 minutes")
    return LSTM()
