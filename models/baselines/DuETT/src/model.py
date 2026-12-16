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


class ScaleNorm(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(math.sqrt(d)))
    def forward(self,x):
        return F.normalize(x,dim=-1,eps=1e-5)*self.gain


class AxisEncoder(nn.Module):
    def __init__(self,width,d,hidden):
        super().__init__()
        self.norm = ScaleNorm(width)
        self.qkv = nn.Linear(width,3*d,bias=False)
        self.combine = nn.Linear(d,width,bias=False)
        self.ff = nn.Sequential(ScaleNorm(width),nn.Linear(width,hidden),nn.GELU(),nn.Linear(hidden,width))
        self.out = ScaleNorm(width)

    def forward(self,x):
        q,k,v = self.qkv(self.norm(x)).unflatten(-1,(3,2,-1)).permute(2,0,3,1,4).unbind(0)
        z = F.scaled_dot_product_attention(q,k,v).transpose(1,2).flatten(2)
        x = x+self.combine(z)
        return self.out(x+self.ff(x))


class DuETT(nn.Module):
    """Supervised DuETT, alternating event (flatten time) and time (flatten events) layers."""
    def __init__(self,d=12,hidden=42):
        super().__init__()
        et,tt = (L+1)*d,(C+1)*d
        self.count = nn.Embedding(2,1)
        self.value = nn.Sequential(nn.Conv1d(2*C,32*C,1,groups=C),nn.BatchNorm1d(32*C),
                                   nn.ReLU(),nn.Conv1d(32*C,d*C,1,groups=C))
        self.static = nn.Sequential(nn.Linear(S,64),nn.ReLU(),nn.Linear(64,d))
        self.rep = nn.Parameter(torch.randn(d))
        self.event_id = nn.Parameter(torch.randn(C+1,et))
        self.time_id = nn.Sequential(nn.Linear(1,10),nn.Tanh(),nn.Linear(10,tt))
        self.rep_time = nn.Parameter(torch.randn(1,1,tt))
        self.events = nn.ModuleList([AxisEncoder(et,d,hidden) for _ in range(2)])
        self.times = nn.ModuleList([AxisEncoder(tt,d,hidden) for _ in range(2)])
        self.read = nn.Sequential(nn.Linear(tt,64),nn.ReLU(),nn.Linear(64,1))
        self.register_buffer("grid",torch.arange(1,L+1).float().view(1,L,1)/L)

    def forward(self,x,h):
        z,m,_,static = observations(x)
        b = x.size(0)
        vals = torch.cat((z.unsqueeze(-1),self.count(m.long())), -1)
        a = self.value(vals.flatten(2).transpose(1,2)).transpose(1,2).reshape(b,L,C,-1)
        a = torch.cat((a,self.static(static)[:,None,None,:].expand(-1,L,1,-1)),2)
        a = torch.cat((a,self.rep.expand(b,1,C+1,-1)),1)
        time = torch.cat((self.time_id(self.grid),self.rep_time),1)
        for event_layer, time_layer in zip(self.events,self.times):
            y = event_layer(a.transpose(1,2).flatten(2)+self.event_id)
            y = y.reshape(b,C+1,L+1,-1).transpose(1,2)
            a = time_layer(y.flatten(2)+time).reshape(b,L+1,C+1,-1)
        return self.read(a[:,-1].flatten(1)).squeeze(1)


def build(horizon_min):
    return DuETT(d=12, hidden=42)
