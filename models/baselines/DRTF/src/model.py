import torch
from torch import nn
from torch.nn import functional as F

CHANNELS, HISTORY = 13, 48


class ResidualBlock(nn.Module):
    def __init__(self, leads):
        super().__init__()
        self.sequence = nn.LSTM(CHANNELS, 300, 2, batch_first=True, bidirectional=True)
        self.readout = nn.Linear(600, HISTORY + leads)

    def forward(self, x):
        values = self.readout(self.sequence(x.contiguous())[0][:, -1])
        return values[:, :HISTORY], values[:, HISTORY:]


class DRTF(nn.Module):
    def __init__(self, leads):
        super().__init__()
        self.blocks = nn.ModuleList([ResidualBlock(leads) for _ in range(7)])

    def forward(self, x, intermediate=False):
        backcast, other = x[:, :, :1], x[:, :, 1:]
        path = None
        stages = []
        for block in self.blocks:
            prior = backcast
            back, forecast = block(torch.cat([backcast, other], dim=-1))
            backcast = backcast - back.unsqueeze(-1)
            path = forecast if path is None else path + forecast
            if intermediate:
                stages.append((path, back, prior.squeeze(-1)))
        return stages if intermediate else path[:, -1]


def build(horizon_min):
    if horizon_min not in (30, 60):
        raise ValueError("Expected 30 or 60 minutes")
    return DRTF(horizon_min // 5)
