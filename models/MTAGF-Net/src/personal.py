"""Personal glucose predictor with the published encoder and fusion variants."""
import torch
from torch import nn
from .moderntcn_block import Block
from .cpfn import PairGate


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
        width = 28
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
    def __init__(self, key, intervention):
        super().__init__()
        self.key = key
        self.intervention = intervention
        lstm = key in {"L_lstm4", "L_lstm0"}
        variant = "lstm" if lstm else "single_scale" if key == "L_lag" else "full"
        self.bg = Encoder(93 if lstm else 46, 32, lstm)
        self.ins = MultiScale([36, 72, 288], variant)
        self.meal = MultiScale([24, 48, 72], variant)
        # In the reference encoder glucose is a sender only.
        incoming = "GIM" if key in {"L_identity", "L_repeat", "L_old_dynamic",
                                    "L_drop_I_G", "L_drop_M_G"} or key.startswith("L_six_minus_") else "IM"
        if key in {"L_none", "L_lstm0"}:
            incoming = ""
        self.edges = []
        for dst in incoming:
            alpha = torch.tensor(.5)
            if key == "L_fixed_alpha":
                self.register_buffer("alpha_" + dst, alpha)
            else:
                setattr(self, "alpha_" + dst, nn.Parameter(alpha))
            for src in "GIM":
                if src == dst or key in (f"L_drop_{src}_{dst}", f"L_six_minus_{src}_{dst}"):
                    continue
                self.edges.append((src, dst))
                if key in {"L_dynamic", "L_old_dynamic"}:
                    setattr(self, f"g_{dst}{src}", PairGate(48))
                proj = nn.Linear(32, 32) if key in {"L_repeat", "L_old_dynamic", "L_project4"} else nn.Identity()
                setattr(self, f"proj_{src}2{dst}", proj)
        self.bn = nn.Identity() if key == "L_bn" else nn.BatchNorm1d(96)
        self.to_token_g = nn.Linear(32, 32)
        self.to_token_i = nn.Linear(32, 32)
        self.to_token_m = nn.Linear(32, 32)
        self.fusion_mlp = (TokenLSTM() if key == "L_token_lstm" else
                           nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 64)))
        self.head = (nn.Sequential(nn.Linear(64, 95), nn.GELU(), nn.Dropout(.2), nn.Linear(95, 1))
                     if key == "L_shallow" else nn.Sequential(nn.Linear(64, 1)))

    def forward(self, g, i, m):
        states = dict(G=self.bg(g), I=self.ins(i), M=self.meal(m))
        return self.decode(states)

    def decode(self, states):
        out = states.copy()
        if self.key == "L_no_self":
            out.update(I=torch.zeros_like(states["I"]), M=torch.zeros_like(states["M"]))
        for src, dst in self.edges:
            if self.intervention in ("L_zero_all", f"L_zero_{src}_{dst}"):
                continue
            scale = getattr(self, "alpha_" + dst).abs()
            gate = getattr(self, f"g_{dst}{src}", None)
            msg = getattr(self, f"proj_{src}2{dst}")(states[src])
            if gate is None:
                update = scale * msg
            else:
                strength = gate(states[dst], states[src])
                # Preserve the original order of operations in mixed precision.
                update = scale * (strength * msg) if self.key == "L_old_dynamic" else scale * strength * msg
            out[dst] = out[dst] + update
        g, i, m = self.bn(torch.cat([out[k] for k in "GIM"], 1)).split(32, 1)
        z = self.fusion_mlp(torch.cat([self.to_token_g(g), self.to_token_i(i), self.to_token_m(m)], 1))
        return self.head(z).squeeze(-1), z


class Personal(nn.Module):
    """MTAGF-Net-P first stage. The 66-value context feeds the extension."""
    def __init__(self, key="L_without_into_G", intervention=""):
        super().__init__()
        self.core = PersonalCore(key, intervention)
        self.g_adapter = nn.Linear(5, 3)

    def forward(self, g, i, m, last):
        if self.core.key == "L_clock":
            g, i, m = g.clone(), i.clone(), m.clone()
            for stream in (g, i, m):
                stream[..., 1:3] = 0.
        if self.core.intervention.startswith("L_"):
            # The matched personal masking control encodes blocks of 256 on CPU,
            # then applies the selected mask to the concatenated states.
            batches = []
            for start in range(0, len(g), 256):
                sl = slice(start, start + 256)
                batches.append((self.core.bg(self.g_adapter(g[sl, -48:])),
                                self.core.ins(i[sl]), self.core.meal(m[sl])))
            states = {k: torch.cat(xs) for k, xs in zip("GIM", zip(*batches))}
            change, z = self.core.decode(states)
        else:
            change, z = self.core(self.g_adapter(g[:, -48:]), i, m)
        short = last.float() + change.float()
        return short, torch.cat((z.float(), (last[:, None]-130.) / 60.,
                                 (short[:, None]-last[:, None]) / 40.), 1)
