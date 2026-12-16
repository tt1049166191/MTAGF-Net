"""Personal glucose predictor with the published encoder and fusion variants."""
import torch
from torch import nn
from .moderntcn_block import Block


class Encoder(nn.Module):
    def __init__(self, width, output, recurrent=False):
        super().__init__()
        self.recurrent = recurrent
        self.width = width
        if recurrent:
            self.lstm = nn.LSTM(3, width, batch_first=True)
            self.proj = nn.Linear(2 * width, output)
        else:
            self.stem = nn.Conv1d(1, width, 1)
            self.blocks = nn.Sequential(Block(31, 5, width, 2 * width, 3, drop=.1))
            self.proj = nn.Linear(6 * width, output)

    def forward(self, x):
        batch, length, variables = x.shape
        if self.recurrent:
            values, _ = self.lstm(x)
        else:
            values = self.stem(x.transpose(1, 2).reshape(batch * variables, 1, length))
            values = self.blocks(values.reshape(batch, variables, self.width, length))
            values = values.permute(0, 3, 1, 2).reshape(batch, length, -1)
        return self.proj(torch.cat([values[:, -1], values.mean(dim=1)], dim=1))


class MultiScale(nn.Module):
    def __init__(self, lags, variant):
        super().__init__()
        single = variant == "single_scale"
        recurrent = variant == "lstm"
        width = 52 if single else 28
        self.lags = lags[-1:] if single else lags
        self.per = nn.ModuleList(Encoder(60 if recurrent else width, width, recurrent)
                                 for _ in self.lags)
        self.aggregate = nn.Sequential(nn.Linear(len(self.lags)*width, 32), nn.GELU(), nn.Linear(32, 32))

    def forward(self, x):
        embeddings = [encoder(x[:, -lag:]) for encoder, lag in zip(self.per, self.lags)]
        return self.aggregate(torch.cat(embeddings, dim=1))


class TokenLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        budget = 96 * 97 + 64 * 97
        h = min(range(1, 128), key=lambda n: abs(4*n*(32+n+2) + n*64 + 64 - budget))
        self.core = nn.LSTM(32, h, batch_first=True)
        self.projection = nn.Linear(h, 64)

    def forward(self, tokens):
        return self.projection(self.core(tokens.reshape(len(tokens), 3, 32))[0][:, -1])


class PersonalCore(nn.Module):
    channels = "GIM"

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.bg = Encoder(93 if variant == "lstm" else 46, 32, variant == "lstm")
        self.ins = MultiScale([36, 72, 288], variant)
        self.meal = MultiScale([24, 48, 72], variant)
        if variant != "gate":
            for receiver in self.channels:
                setattr(self, "alpha_" + receiver, nn.Parameter(torch.tensor(.5)))
                for sender in self.channels:
                    if sender != receiver:
                        setattr(self, f"proj_{sender}2{receiver}", nn.Linear(32, 32))
        self.bn = nn.BatchNorm1d(96)
        self.to_token_g = nn.Linear(32, 32)
        self.to_token_i = nn.Linear(32, 32)
        self.to_token_m = nn.Linear(32, 32)
        self.fusion_mlp = (TokenLSTM() if variant == "fusion" else
                           nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 64)))
        self.head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(.2),
                                  nn.Linear(64, 32), nn.GELU(), nn.Dropout(.2), nn.Linear(32, 1))

    def forward(self, g, i, m):
        original = [self.bg(g), self.ins(i), self.meal(m)]
        updated = list(original)
        if self.variant != "gate":
            for dst, receiver in enumerate(self.channels):
                magnitude = getattr(self, "alpha_" + receiver).abs()
                for src, sender in enumerate(self.channels):
                    if sender != receiver:
                        project = getattr(self, f"proj_{sender}2{receiver}")
                        updated[dst] = updated[dst] + magnitude * project(original[src])
        g, i, m = self.bn(torch.cat(updated, 1)).split(32, dim=1)
        tokens = torch.cat((self.to_token_g(g), self.to_token_i(i), self.to_token_m(m)), dim=1)
        fused = self.fusion_mlp(tokens)
        hidden = self.head[:-1](fused)
        return self.head[-1](hidden).squeeze(-1), fused, hidden


class Personal(nn.Module):
    """Load a 30-minute checkpoint. The optional state feeds the extension head."""
    def __init__(self, variant="full"):
        super().__init__()
        if variant not in {"full", "lstm", "single_scale", "clock", "fusion", "gate"}:
            raise ValueError(variant)
        self.core = PersonalCore(variant)
        self.g_adapter = nn.Linear(5, 3)

    def forward(self, g, i, m, last, return_state=False):
        if self.core.variant == "clock":
            g, i, m = g.clone(), i.clone(), m.clone()
            for stream in (g, i, m):
                stream[..., 1:3] = 0.
        delta, fused, hidden = self.core(self.g_adapter(g[:, -48:]), i, m)
        short = last.float() + delta.float()
        if not return_state:
            return short
        context = torch.cat((fused.float(), hidden.float(), (last[:, None]-130.) / 60.,
                             (short[:, None]-last[:, None]) / 40.), dim=1)
        return short, context
