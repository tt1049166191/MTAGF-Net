import torch
from torch import nn
from torch.nn import functional as F

class SourceMultiLag(nn.Module):
    def __init__(self, lengths, hidden=7):
        super().__init__()
        self.lengths = list(lengths)
        self.branches = nn.ModuleList([nn.LSTM(2, hidden, batch_first=True) for _ in lengths])
        self.aggregate = nn.LSTM(len(lengths), hidden, batch_first=True)

    def forward(self, x):
        # Source Keras: each hidden vector -> (B,7,1), concat -> (B,7,3).
        vectors = [layer(x[:, -length:])[1][0][-1] for length, layer in zip(self.lengths, self.branches)]
        sequence = torch.stack(vectors, dim=-1)
        return self.aggregate(sequence)[1][0][-1].unsqueeze(-1)


class KerasFinalAxisBN(nn.Module):
    """Keras population-variance moving update, avoiding torch's unbiased update."""
    def __init__(self, features=4, epsilon=.001, momentum=.99):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.register_buffer('moving_mean', torch.zeros(features))
        self.register_buffer('moving_variance', torch.ones(features))
        self.epsilon, self.momentum = epsilon, momentum

    def forward(self, x):
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        if self.training:
            mean = work.mean(dim=(0, 1))
            variance = work.var(dim=(0, 1), unbiased=False)
            with torch.no_grad():
                self.moving_mean.mul_(self.momentum).add_(mean.detach(), alpha=1-self.momentum)
                self.moving_variance.mul_(self.momentum).add_(variance.detach(), alpha=1-self.momentum)
        else:
            mean, variance = self.moving_mean, self.moving_variance
        return (work-mean) * torch.rsqrt(variance+self.epsilon) * self.weight + self.bias


class ACDL2022Rebuilt(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.insulin = SourceMultiLag(cfg['insulin_lags'], cfg['channel_hidden'])
        self.meal = SourceMultiLag(cfg['meal_lags'], cfg['channel_hidden'])
        self.bn = KerasFinalAxisBN(cfg['fusion_features'], cfg['bn_epsilon'], cfg['bn_keras_momentum'])
        self.fusion = nn.LSTM(cfg['fusion_features'], cfg['fusion_hidden'], batch_first=True)
        first, second = cfg['fc_hidden']
        self.head = nn.Sequential(nn.Linear(cfg['fusion_hidden'],first), nn.ReLU(), nn.Dropout(cfg['dropout'][0]),
                                  nn.Linear(first,second), nn.ReLU(), nn.Dropout(cfg['dropout'][1]), nn.Linear(second,1))
        self.register_buffer('target_minimum', torch.tensor(float(cfg.get('target_minimum',0))))
        self.register_buffer('target_span', torch.tensor(float(cfg.get('target_span',1))))
        self.apply(self._initialize)

    @staticmethod
    def _initialize(layer):
        if isinstance(layer, nn.LSTM):
            nn.init.xavier_uniform_(layer.weight_ih_l0)
            nn.init.orthogonal_(layer.weight_hh_l0)
            nn.init.zeros_(layer.bias_ih_l0)
            nn.init.zeros_(layer.bias_hh_l0)
            with torch.no_grad(): layer.bias_ih_l0[layer.hidden_size:2*layer.hidden_size].fill_(1)
        elif isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def normalized_forward(self, G, I, M):
        if G.shape[1:] != (7,2) or I.shape[1:] != (60,2) or M.shape[1:] != (48,2):
            raise ValueError('Expected G7x2, I60x2, M48x2, ordered time/value')
        features = torch.cat([G, self.insulin(I), self.meal(M)], dim=-1)
        features = self.bn(features)
        hidden = self.fusion(features)[1][0][-1]
        return self.head(hidden).squeeze(-1)

    def forward(self, G, I, M, last_glucose=None):
        return self.normalized_forward(G,I,M) * self.target_span + self.target_minimum


class MaskAdaptedACDL(nn.Module):
    def __init__(self,config):
        super().__init__();self.core=ACDL2022Rebuilt(config)
        with torch.random.fork_rng(devices=[]):
            self.g_adapter=nn.Linear(4,2)
            with torch.no_grad():
                self.g_adapter.weight.zero_();self.g_adapter.weight[:,:2].copy_(torch.eye(2));self.g_adapter.bias.zero_()
    def forward(self,G,I,M):return self.core(self.g_adapter(G),I,M)


SETTINGS = {
    "insulin_lags": [
        20,
        40,
        60
    ],
    "meal_lags": [
        16,
        32,
        48
    ],
    "channel_hidden": 7,
    "fusion_hidden": 256,
    "fc_hidden": [
        256,
        64
    ],
    "fusion_features": 4,
    "bn_epsilon": 0.001,
    "bn_keras_momentum": 0.99,
    "dropout": [
        0.2,
        0.1
    ]
}
class ACDL(nn.Module):
    """The checkpoint supplies the training minimum and span as registered buffers."""
    def __init__(self, config):
        super().__init__()
        self.core = MaskAdaptedACDL(config)

    def forward(self, glucose, insulin, meals, last=None):
        return self.core(glucose, insulin, meals).float()


def build(horizon_min):
    return ACDL(SETTINGS)
