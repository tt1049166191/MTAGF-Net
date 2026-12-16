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


def sinusoid(length, width):
    phase = torch.outer(torch.arange(length).float(), 10000 ** (-torch.arange(0, width, 2).float()/width))
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)


class GraphForecast(nn.Module):
    """t-PatchGNN: transformable temporal convolution, Transformer and learned two-hop graph."""
    def __init__(self, d=40, time=6, nodes=10, patches=8, ff=2048):
        super().__init__()
        self.patches = patches
        self.te = nn.Linear(1, time)
        self.kernel = nn.Sequential(nn.Linear(1+time,d-1),nn.ReLU(),nn.Linear(d-1,d-1),
                                    nn.ReLU(),nn.Linear(d-1,(1+time)*(d-1)))
        self.bias = nn.Parameter(torch.randn(d-1))
        self.register_buffer("position",sinusoid(patches,d))
        self.temporal = nn.TransformerEncoderLayer(d,4,ff,batch_first=True)
        self.nodes = nn.Parameter(torch.randn(2,C,nodes))
        self.gate = nn.ModuleList([nn.Linear(d+nodes,1) for _ in range(2)])
        self.projection = nn.ModuleList([nn.Linear(d,nodes) for _ in range(2)])
        self.propagate = nn.Linear(3*d,d)
        self.agg = nn.Linear(d*patches,d)
        self.decoder = nn.Sequential(nn.Linear(d+time+S,d), nn.ReLU(), nn.Linear(d,d), nn.ReLU(), nn.Linear(d,1))

    def time_embedding(self,t):
        z = self.te(t.unsqueeze(-1))
        return torch.cat((z[..., :1],z[..., 1:].sin()),-1)

    def forward(self,x,h):
        z,mask,t,static = observations(x)
        b,p = len(x),self.patches
        v = torch.cat((z.unsqueeze(-1),self.time_embedding(t)), -1).transpose(1,2)
        v = v.reshape(b*C*p,L//p,-1)
        m = mask.transpose(1,2).reshape(b*C*p,L//p,1)
        weights = self.kernel(v).masked_fill(~m,-1.e4).softmax(1)
        u = weights.unflatten(-1,(-1,v.size(-1))) * (v*m).unsqueeze(-2)
        features = F.relu(u.sum((1,3)) + self.bias)
        patches = torch.cat((features,m.any(1).to(features.dtype)),1).reshape(b*C,p,-1)
        state = self.temporal(patches + self.position).reshape(b,C,p,-1).transpose(1,2)
        dynamic = []
        for i in range(2):
            base = self.nodes[i].expand(b,p,-1,-1)
            gate = self.gate[i](torch.cat((state,base),-1)).tanh().relu()
            dynamic.append(base+gate*self.projection[i](state))
        graph = F.relu(dynamic[0] @ dynamic[1].transpose(-1,-2)).softmax(-1).transpose(-1,-2)
        hop = graph @ state
        out = self.propagate(torch.cat((state,hop,graph@hop),-1)[:,:,0]).relu()
        query = self.time_embedding(h)
        return self.decoder(torch.cat((self.agg(out.flatten(1)),query,static),1)).squeeze(1)


def build(horizon_min):
    return GraphForecast(d=40, time=6, nodes=10, patches=8, ff=1952)
