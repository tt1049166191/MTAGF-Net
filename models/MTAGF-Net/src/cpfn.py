"""Cross-patient point predictor. Paths are named by sender, then receiver."""
import torch
from torch import nn


class PairGate(nn.Module):
    def __init__(self, hidden=24, output=32):
        super().__init__()
        self.ln = nn.LayerNorm(64)
        self.net = nn.Sequential(nn.Linear(64, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, output))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.)

    def forward(self, receiver, sender, factor=.5):
        return torch.sigmoid(factor * self.net(self.ln(torch.cat([receiver, sender], 1))))


def encoder(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.LayerNorm(width), nn.GELU(),
                         nn.Linear(width, width), nn.GELU(), nn.Linear(width, 32))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.att = nn.MultiheadAttention(32, 4, batch_first=True)
        self.n1 = nn.LayerNorm(32)
        self.n2 = nn.LayerNorm(32)
        self.ff = nn.Sequential(nn.Linear(32, 315), nn.GELU(), nn.Linear(315, 32))

    def forward(self, x):
        u = x.reshape(-1, 3, 32)
        u = self.n1(u + self.att(u, u, u, need_weights=False)[0])
        return self.n2(u + self.ff(u)).flatten(1)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(96, 128), nn.GELU(), nn.Linear(128, 96))

    def forward(self, x):
        return x + self.f(x)


class CPFN(nn.Module):
    def __init__(self, key="CP_single", intervention=""):
        super().__init__()
        mode = key.removeprefix("CP_").removeprefix("Hold_CP_")
        self.mode = mode
        self.intervention = intervention
        self.branches = nn.ModuleList([encoder(67, 80), encoder(33, 64), encoder(33, 64)])
        self.edges = [(i, j) for i in range(3) for j in range(3) if i != j
                      and mode != f"drop_{'GIM'[j]}_{'GIM'[i]}"]
        if mode in {"none", "attention", "concat"}:
            self.edges = []
        if mode == "attention":
            self.alt = Attention()
        if mode == "concat":
            self.alt = Residual()
        if self.edges:
            a = torch.full((3,), .5)
            if mode == "fixed_alpha":
                self.register_buffer("a", a)
            else:
                self.a = nn.Parameter(a)
        if mode == "shared":
            self.shared = PairGate(95)
        elif mode == "static":
            self.gain = nn.Parameter(torch.full((6, 32), -2.))
        elif mode != "unit":
            self.gates = nn.ModuleList(PairGate(30, 1) if mode == "scalar" else PairGate()
                                       for _ in self.edges)
        self.proj = nn.ModuleList(nn.Identity() if mode == "identity" else nn.Linear(32, 32)
                                  for _ in self.edges)
        self.fuse = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 64), nn.GELU(), nn.Dropout(.10))
        if mode == "experts":
            self.readout = nn.Linear(64, 3)
            self.router = nn.Sequential(nn.Linear(131, 32), nn.GELU(), nn.Linear(32, 3))
        elif mode == "linear":
            self.single = nn.Sequential(nn.Linear(131, 1))
        else:
            width = 68 if mode == "no_skip_cap" else 34
            self.single = nn.Sequential(nn.Linear(64 if mode.startswith("no_skip") else 131, width),
                                        nn.GELU(), nn.Linear(width, 1))

    def forward(self, glucose, insulin, meal, last):
        states = [net(x) for net, x in zip(self.branches, (glucose, insulin, meal))]
        out = [torch.zeros_like(x) for x in states] if self.mode == "no_self" else states.copy()
        for j, (dst, src) in enumerate(self.edges):
            edge = f"{'GIM'[src]}_{'GIM'[dst]}"
            if self.intervention in ("CP_zero_all", "CP_zero_" + edge):
                continue
            if self.mode == "unit" or self.intervention == "CP_one_all":
                gate = 1.
            elif self.mode == "static":
                gate = (.5 * self.gain[j]).sigmoid()
            elif self.mode == "shared":
                gate = self.shared(states[dst], states[src])
            else:
                factor = {"temp1": 1., "temp4": .25}.get(self.mode, .5)
                gate = self.gates[j](states[dst], states[src], factor)
            out[dst] = out[dst] + self.a[dst].abs() * gate * self.proj[j](states[src])
        z = torch.cat(out, 1)
        z = self.fuse(self.alt(z) if hasattr(self, "alt") else z)
        features = z if self.mode.startswith("no_skip") else torch.cat([z, glucose], 1)
        if self.mode == "experts":
            return ((last[:, None] + self.readout(z)) * self.router(features).softmax(-1)).sum(1)
        return last + self.single(features)[:, 0]
