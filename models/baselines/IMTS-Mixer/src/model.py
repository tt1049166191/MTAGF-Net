import math
import torch
from torch import nn
from torch.nn import functional as F

C, L, S = 7, 48, 6
N = C + S


def observations(x):
    z = x[..., :C]
    # CGM is a new measurement only in its fresh bin. Dose is the integrated
    # total per covered bin. Meal tokens represent nonzero recorded amounts.
    ones = torch.ones_like(x[..., 1:6], dtype=torch.bool)
    m = torch.cat((x[..., 3:4] > .5, ones, x[..., 13:14] > .5), -1)
    t = torch.arange(1, L+1, device=x.device, dtype=x.dtype)[None, :, None] / L
    gtime = t - x[..., 4:5] / 8
    ts = torch.cat((gtime, t.expand(x.size(0), L, C-1)), -1)
    return z.masked_fill(~m, 0), m, ts, x[:, -1, C:N]


class MixLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.across = nn.Sequential(nn.RMSNorm((d,C)),nn.Linear(C,C),nn.ReLU())
        self.within = nn.Sequential(nn.RMSNorm((C,d)),nn.Linear(d,d),nn.ReLU())

    def forward(self,z):
        u = z + self.across(z.transpose(1,2)).transpose(1,2)
        return u + self.within(u)


class ImtsMixer(nn.Module):
    """ISCAM, residual mixing of representations and channels, continuous-time query."""
    def __init__(self,d=192,hidden=128,dec=128):
        super().__init__()
        def pair():
            return nn.Sequential(nn.Linear(2,hidden),nn.ReLU(),nn.Linear(hidden,d))
        self.embed, self.logits = pair(), pair()
        self.offset = nn.Parameter(torch.randn(C,d))
        self.mix = nn.ModuleList([MixLayer(d) for _ in range(2)])
        self.last_mix = nn.Sequential(nn.RMSNorm((d,C)),nn.Linear(C,C),nn.ReLU())
        self.project = nn.Sequential(nn.RMSNorm((C,d)),nn.Linear(d,dec))
        self.query = nn.Sequential(nn.Linear(1,hidden),nn.ReLU(),nn.Linear(hidden,dec))
        self.read = nn.Linear(dec+S,1)

    def forward(self,x,h):
        z,m,t,static = observations(x)
        pair = torch.stack((z,t),-1)
        weight = self.logits(pair).masked_fill(~m.unsqueeze(-1),-1.e4).softmax(1)
        y = (weight*self.embed(pair)).sum(1) * m.any(1).unsqueeze(-1) + self.offset
        for layer in self.mix:
            y = y + layer(y)
        y = y + self.last_mix(y.transpose(1,2)).transpose(1,2)
        ctx = self.project(y)[:,0] * self.query(h[:,None])
        return self.read(torch.cat((ctx,static),1)).squeeze(1)


def build(horizon_min):
    return ImtsMixer(d=208, hidden=144, dec=128)
