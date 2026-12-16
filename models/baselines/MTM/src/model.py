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


class TokenMixing(nn.Module):
    """MTM on a fixed-length grid. Empty tokens remain masked at all scales."""
    def __init__(self,d,drop=.1):
        super().__init__()
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(4)])
        self.qkv = nn.ModuleList([nn.Linear(d,3*d) for _ in range(3)])
        self.scale = nn.Parameter(torch.full((4,d),1.e-5))
        self.ff = nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
        self.dropout = nn.Dropout(drop)
        pe = sinusoid(L+1,d)
        self.register_buffer('sine', pe[:,None,0::2])
        self.register_buffer('cosine', pe[:,None,1::2])

    def rotate(self,x):
        a,b = x.unflatten(-1,(-1,2)).unbind(-1)
        s,c = self.sine[:x.size(1)],self.cosine[:x.size(1)]
        return torch.stack((c*a-s*b,s*a+c*b),-1).flatten(-2)

    def temporal(self,x,m,stage):
        q,k,v = self.qkv[stage](x).chunk(3,-1)
        q,k = self.rotate(q).transpose(1,2), self.rotate(k).transpose(1,2)
        score = (q @ k.transpose(-1,-2))/math.sqrt(x.size(-1))
        valid = m.transpose(1,2)
        if stage == 0:
            attn = score.masked_fill(~valid.unsqueeze(-2),-1e4).softmax(-1)
            attn = self.dropout(attn)*valid.unsqueeze(-1)
        else:
            damp = torch.where(valid,1.,1./x.size(1))
            attn = self.dropout(score.softmax(-1)*damp.unsqueeze(-2))
        return (attn@v.transpose(1,2)).transpose(1,2),attn

    def forward(self,z,m,cls):
        x = torch.cat((cls,z),1)
        valid = F.pad(m,(0,0,1,0),value=True)
        y,weights = self.temporal(self.norm[0](x),valid,0)
        x = x+self.scale[0]*y
        # Per timestamp, substitute the channel most attended to by its class token.
        index = weights[:,:,0].masked_fill(~valid.transpose(1,2),-1).argmax(1)
        feat = self.norm[1](x)
        selected = feat.gather(2,index[:,:,None,None].expand(-1,-1,1,x.size(-1)))
        mixed = torch.where(valid.unsqueeze(-1),feat,selected)
        x = x + self.scale[1]*self.temporal(mixed,valid,1)[0]
        q,k,v = self.qkv[2](self.norm[2](x)).chunk(3,-1)
        a = (q@k.transpose(-1,-2))/math.sqrt(q.size(-1))
        a = self.dropout(a.masked_fill(~valid.unsqueeze(2),-1e4).softmax(-1))
        x = x+self.scale[2]*(a@v)*valid.unsqueeze(-1)
        keep = self.dropout(x.new_ones(len(x),1,1,1))
        x = x + self.scale[3]*self.ff(self.norm[3](x))*keep
        return x[:,1:],x[:,:1]


class MTM(nn.Module):
    def __init__(self,d=56):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(C,d))
        self.cls = nn.Parameter(torch.rand(C,d))
        self.register_buffer('pe',sinusoid(L,d)[:,None,:])
        self.layers = nn.ModuleList([TokenMixing(d) for _ in range(3)])
        self.reduce = nn.ModuleList([nn.Linear(2*d,d) for _ in range(2)])
        self.read = nn.Sequential(nn.Linear(d+S,4*d),nn.GELU(),nn.Dropout(.1),nn.Linear(4*d,1))

    def forward(self,x,h):
        z,m,_,static = observations(x)
        y = z.unsqueeze(-1)*self.emb+self.pe
        cls = self.cls.expand(x.size(0),1,-1,-1)
        y,cls = self.layers[0](y,m,cls)
        for i,proj in enumerate(self.reduce):
            pair = y.unflatten(1,(-1,2))
            mask = m.unflatten(1,(-1,2)).unsqueeze(-1)
            m = mask.any(2).squeeze(-1)
            high = pair.masked_fill(~mask,-1.e4).amax(2).masked_fill(~m.unsqueeze(-1),0.)
            avg = (pair*mask).sum(2)/mask.sum(2).clamp_min(1)
            y = proj(torch.cat((high,avg),-1))
            y,cls = self.layers[i+1](y,m,cls)
        return self.read(torch.cat((cls[:,0].amax(1),static),-1)).squeeze(1)


def build(horizon_min):
    return MTM(d=56)
