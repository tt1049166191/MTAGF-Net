import torch
from torch import nn
from torch.nn import functional as F

CHANNELS, HISTORY = 13, 48


class TemporalBlock(nn.Module):
    def __init__(self, incoming, width, dilation):
        super().__init__()
        self.padding = 2 * dilation
        self.convs = nn.ModuleList([nn.utils.parametrizations.weight_norm(
            nn.Conv1d(channels, width, 3, dilation=dilation)) for channels in (incoming, width)])
        self.drop = nn.Dropout(.20)
        self.skip = nn.Conv1d(incoming, width, 1) if incoming != width else nn.Identity()

    def forward(self, x):
        branch = x
        for conv in self.convs:
            branch = self.drop(F.relu(conv(F.pad(branch, (self.padding, 0)))))
        return F.relu(self.skip(x) + branch)


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(*[TemporalBlock(width, 64, d)
                                      for width, d in zip((CHANNELS, 64, 64, 64), (1, 2, 4, 8))])
        self.readout = nn.Linear(64, 1)

    def forward(self, x):
        return self.readout(self.blocks(x.transpose(1, 2))[:, :, -1]).squeeze(-1)


def build(horizon_min):
    if horizon_min not in (30, 60):
        raise ValueError("Expected 30 or 60 minutes")
    return TCN()
