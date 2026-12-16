import torch
from torch import nn
from torch.nn import functional as F

STREAMS, FEATURES, Z = 5, 98, 98


def zero(in_features, out_features):
    w=nn.Linear(in_features,out_features)
    nn.init.zeros_(w.weight);nn.init.zeros_(w.bias)
    return w


def mlp(in_features, hidden, out_features):
    return nn.Sequential(nn.Linear(in_features,hidden),nn.GELU(),nn.Dropout(.10),zero(hidden,out_features))


class Local(nn.Module):
    """A compact multi-receptive-field reader of raw causal past, only for H60."""
    def __init__(self):
        super().__init__();self.stem=nn.Conv1d(STREAMS,20,1)
        self.short=nn.Conv1d(20,20,3,groups=20);self.long=nn.Conv1d(20,20,5,dilation=3,groups=20)
        self.readout=mlp(FEATURES+40,36,6)

    def forward(self,z,x):
        h=self.stem(x)
        v=F.gelu(h+self.short(F.pad(h,(2,0)))+self.long(F.pad(h,(12,0))))
        return self.readout(torch.cat([z,v[:,:,-1],v.mean(-1)],1))


class Wide(nn.Module):
    def __init__(self):
        super().__init__();self.local=Local();self.local.readout=mlp(Z+40,64,6)

    def forward(self,z,x):return self.local(z,x)


class StateOnlyHead(nn.Module):
    """Use the same normalized state, H30 anchor and six supervised offsets."""
    def __init__(self, name):
        super().__init__()
        assert name == "T00_wide_local"
        self.readout = mlp(98, 91, 6)

    def forward(self, z, history, current, short):
        return short[:, None] + self.readout(z)

class Extension(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Wide()

    def forward(self, state, history, current, short):
        return short[:, None] + self.net(state[:, :98], history)
