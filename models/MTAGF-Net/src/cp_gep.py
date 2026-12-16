import torch
from torch import nn
from torch.nn import functional as F

class PairGate(nn.Module):
    def __init__(self, dimA: int, dimB: int, hidden: int = 128, bias_init: float = -2.0):
        super().__init__()
        self.ln = nn.LayerNorm(dimA + dimB)
        self.net = nn.Sequential(
            nn.Linear(dimA + dimB, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dimA),
        )

        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, bias_init)

    def forward(self, A: torch.Tensor, B: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
        x = self.ln(torch.cat([A, B], dim=1))
        return torch.sigmoid(temperature * self.net(x))


def encoder(inp,width):
    return nn.Sequential(nn.Linear(inp,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,32))


class Evidence(nn.Module):
    def __init__(self,shape=(67,33,33)):
        super().__init__();g,i,m=shape
        assert i==m
        self.branches=nn.ModuleList([encoder(g,112),encoder(i,92),encoder(m,92)])
        self.edges=tuple((a,b) for a in range(3) for b in range(3) if a!=b)
        self.gates=nn.ModuleList(PairGate(32,32,hidden=48,bias_init=-2.) for _ in self.edges)
        self.proj=nn.ModuleList(nn.Linear(32,32) for _ in self.edges)
        for p in self.proj: nn.init.normal_(p.weight,std=.01);nn.init.zeros_(p.bias)
        self.a=nn.Parameter(torch.full((3,),.5))
        self.fuse=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,64),nn.GELU(),nn.Dropout(.10))
        self.readout=nn.Linear(64,3)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)
        self.router=nn.Sequential(nn.Linear(64+g,32),nn.GELU(),nn.Linear(32,3))

    def forward(self,G,I,M,last):
        x=[p(v) for p,v in zip(self.branches,(G,I,M))];y=list(x)
        for p,g,(a,b) in zip(self.proj,self.gates,self.edges): y[a]=y[a]+self.a[a].abs()*g(x[a],x[b],.5)*p(x[b])
        z=self.fuse(torch.cat(y,1));d=self.readout(z)
        logits=self.router(torch.cat([z,G],1));pred=last[:,None]+d
        return (logits.softmax(-1)*pred).sum(1),logits,pred
