import torch
from torch import nn
from torch.nn import functional as F

class PatchTransformer(nn.Module):
    """Local adaptation of channel-wise patch attention with aligned exogenous histories."""

    patch = 8
    width = 32

    def __init__(self):
        super().__init__()
        widths = (5, 3, 3)
        self.patch_input = nn.ModuleList(nn.Linear(f * self.patch, self.width) for f in widths)
        self.position = nn.Parameter(torch.empty(36, self.width))
        nn.init.normal_(self.position, std=.02)
        layer = nn.TransformerEncoderLayer(self.width, 4, 64, .1, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.fusion = nn.Sequential(nn.Linear(6*self.width, 64), nn.GELU(), nn.Dropout(.1), nn.Linear(64, 1))

    def forward(self, g, i, m, last):
        summaries = []
        for project, stream in zip(self.patch_input, (g, i, m)):
            feature = project(stream.reshape(stream.shape[0], -1, self.patch * stream.shape[2]))
            z = self.encoder(feature + self.position[-feature.shape[1]:])
            summaries.extend([z[:, -1], z.mean(dim=1)])
        return last.float() + self.fusion(torch.cat(summaries, dim=1)).squeeze(-1).float()


def build(horizon_min):
    return PatchTransformer()
