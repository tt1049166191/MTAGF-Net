import torch
from torch import nn
from torch.nn import functional as F

class Trajectory(nn.Module):
    def __init__(self, sizes=(21, 16, 76, 28), patients=12, arm="mixed_state"):
        super().__init__()
        self.arm = arm
        self.glucose = nn.Sequential(nn.Linear(sum(sizes[:3]), 96), nn.LayerNorm(96), nn.SiLU(),
                                     nn.Dropout(.13), nn.Linear(96, 48), nn.SiLU())
        self.events = nn.Sequential(nn.Linear(sizes[3], 36), nn.LayerNorm(36), nn.SiLU(), nn.Linear(36, 24))
        self.person = nn.Embedding(patients, 8)
        nn.init.normal_(self.person.weight, std=.05)
        self.context = nn.Sequential(nn.Linear(48+24+24+8, 80), nn.LayerNorm(80), nn.SiLU(),
                                      nn.Dropout(.15), nn.Linear(80, 56), nn.SiLU())
        self.gating = nn.Linear(48, 24)
        self.register_buffer("lead", torch.arange(1,13)/12)
        if arm not in ("damped_state", "mixed_state"):
            raise ValueError(arm)
        self.count = 3 if arm == "mixed_state" else 1
        self.readout = nn.Linear(56, self.count*10)
        self.mixture = nn.Linear(56, self.count)
        nn.init.xavier_uniform_(self.readout.weight, gain=.2)
        nn.init.zeros_(self.readout.bias)

    def forward(self, g, trend, patch, event, patient):
        glu = self.glucose(torch.cat((g, trend, patch), dim=1))
        drive = self.events(event)
        pp = self.person(patient)
        z = self.context(torch.cat((glu, drive, drive*self.gating(glu).sigmoid(), pp), dim=1))
        p = self.readout(z).view(len(z),self.count,10)
        led = self.lead[None,None,:]
        damping = .5 + 9*p[:,:,4:7].sigmoid()
        integration = -torch.expm1(-damping[:,:,:,None]*led[:,:,None,:])/damping[:,:,:,None]
        direction = (p[:,:,:3,None]*integration).sum(2) + p[:,:,3:4]*led
        impulse = (p[:,:,7:8]*led + p[:,:,8:9]*led.square()) * torch.exp(-(.7+3*p[:,:,9:10].sigmoid())*led)
        return ((direction+impulse)*self.mixture(z).softmax(1)[:,:,None]).sum(1)


def objective(path, labels, mask, last):
    residual = path-labels
    delta = residual.abs()
    weight = mask.to(residual.dtype)
    actual = (labels*30+last[:,None]).clamp_min(55)
    base = residual.square()/(1+.14*delta) + .21*(delta+.03)*(130/actual)
    w = base.new_tensor([.12,.14,.16,.18,.24,.80,.24,.30,.38,.48,.62,1.65])
    level = (base*weight*w).sum()/(weight*w).sum().clamp_min(1)
    overlap = weight[:,3:]*weight[:,:-3]
    motion = F.smooth_l1_loss(path[:,3:]-path[:,:-3], labels[:,3:]-labels[:,:-3], reduction="none")
    return level+.12*(motion*overlap).sum()/overlap.sum().clamp_min(1)
