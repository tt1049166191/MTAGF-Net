import torch
from torch import nn
from torch.nn import functional as F

CHANNELS, HISTORY = 13, 48


class DRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.dilations = (1, 2, 4)
        self.layers = nn.ModuleList([nn.RNN(width, 32, batch_first=True) for width in (CHANNELS, 32, 32)])
        self.readout = nn.Linear(32, 1)

    def forward(self, x):
        batch, steps, _ = x.shape
        for dilation, layer in zip(self.dilations, self.layers):
            # Each phase is an ordinary recurrent sequence with its own hidden state.
            x = x.reshape(batch, steps // dilation, dilation, -1).transpose(1, 2)
            x = layer(x.reshape(batch * dilation, steps // dilation, -1))[0]
            x = x.reshape(batch, dilation, steps // dilation, -1).transpose(1, 2).reshape(batch, steps, -1)
        return self.readout(x[:, -1]).squeeze(-1)


def build(horizon_min):
    if horizon_min not in (30, 60):
        raise ValueError("Expected 30 or 60 minutes")
    return DRNN()
