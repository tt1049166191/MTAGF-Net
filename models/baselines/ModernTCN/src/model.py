import math
import torch
from torch import nn
from torch.nn import functional as F

C, L, S = 7, 48, 6
N = C + S


class ModernBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        nc = N*d
        def temporal(k):
            return nn.Sequential(nn.Conv1d(nc,nc,k,padding=k//2,groups=nc,bias=False), nn.BatchNorm1d(nc))
        def pointwise(groups):
            return nn.Sequential(nn.Conv1d(nc,2*nc,1,groups=groups),nn.Dropout(.1),nn.GELU(),
                                 nn.Conv1d(2*nc,nc,1,groups=groups),nn.Dropout(.1))
        self.large, self.small = temporal(13), temporal(3)
        self.norm = nn.BatchNorm1d(d)
        self.feature, self.variable = pointwise(N), pointwise(d)

    def forward(self, x):
        b,n,d,p = x.shape
        z = x.flatten(1,2)
        z = self.norm((self.large(z) + self.small(z)).reshape(b*n,d,p))
        z = self.feature(z.view(b,n*d,p)).view(b,n,d,p).transpose(1,2)
        return x + self.variable(z.flatten(1,2)).view(b,d,n,p).transpose(1,2)


class ModernTCN(nn.Module):
    def __init__(self, d=36):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1,d,4,stride=2),nn.BatchNorm1d(d))
        self.blocks = nn.Sequential(ModernBlock(d),ModernBlock(d))
        self.read = nn.Linear(L//2*d, 1)

    def forward(self,x,h):
        z = x[..., :N].transpose(1,2).reshape(-1,1,L)
        y = self.stem(F.pad(z,(0,2),mode='replicate')).unflatten(0,(-1,N))
        return self.read(self.blocks(y)[:,0].flatten(1)).squeeze(1)


def build(horizon_min):
    return ModernTCN(d=35)
