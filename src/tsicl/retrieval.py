"""Two independent attention heads over observed target history."""

import torch
from torch import nn
from torch.nn import functional as F


class _TargetRead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.out = nn.Linear(16, d, bias=False)
        self.value = nn.Linear(d, 16)

    def _read(self, query, key, target, mask):
        v = self.value(target)
        z = F.scaled_dot_product_attention(
            query.to(v)[:, None], key.to(v)[:, None], v[:, None], attn_mask=mask[:, None, None]
        )
        return self.out(z[:, 0])


class CovariateRetrieval(_TargetRead):
    """Match each forecast query to the mean observed covariate embedding at each past step."""

    def __init__(self, d):
        super().__init__(d)
        self.key = nn.Linear(d, 16)
        self.query = nn.Linear(d, 16)

    def forward(self, q, target, cov, observed, mask):
        length = target.size(1)
        pooled = cov.masked_fill(~observed[..., None], 0).sum(1) / observed.sum(1).clamp_min(1).unsqueeze(-1)
        if pooled.size(1) > length:
            q = q + pooled[:, length:]
        return self._read(self.query(q), self.key(pooled[:, :length]), target, mask)


class PeriodicRetrieval(_TargetRead):
    """Match past and future phases with a learned weight per period."""

    def __init__(self, d):
        super().__init__(d)
        periods = torch.tensor([2.0, 7.0, 12.0, 24.0, 48.0, 168.0, 365.0, 720.0])
        self.register_buffer("omega", 2 * torch.pi / periods)
        self.weight = nn.Parameter(torch.ones_like(periods))

    def forward(self, target, context, queries, mask):
        phase = torch.cat((context, queries), dim=1).float() * self.omega
        features = torch.cat((phase.sin(), phase.cos()), -1)
        key, query = features.split((context.size(1), queries.size(1)), dim=1)
        return self._read(query * self.weight.repeat(2) * 4, key, target, mask)
