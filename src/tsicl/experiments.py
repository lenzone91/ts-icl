"""Small residual retrieval heads. Historical target labels only."""
import torch
from torch import nn
from torch.nn import functional as F


class Retrieval(nn.Module):
    def __init__(self, d, periodic):
        super().__init__()
        self.periodic = periodic
        self.out = nn.Linear(16, d, bias=False)
        self.value = nn.Linear(d, 16)
        if periodic:
            self.register_buffer("omega", 2*torch.pi / torch.tensor([2., 7., 12., 24., 48., 168., 365., 720.]))
            self.weight = nn.Parameter(torch.ones(8))
        else:
            self.key = nn.Linear(d, 16)
            self.query = nn.Linear(d, 16)

    def forward(self, q, values, observed, time, steps, mask):
        t = mask.size(1)
        if self.periodic:
            phase = steps.float() * self.omega
            features = torch.cat((phase.sin(), phase.cos()), -1)
            key = features[:, :t]
            query = features[:, t:] * self.weight.repeat(2) * 4
        else:
            cov = values[:, 1:].masked_fill(~observed[:, 1:, :, None], 0)
            pooled = cov.sum(1) / observed[:, 1:].sum(1).clamp_min(1).unsqueeze(-1)
            key = self.key(time[:, :t] + pooled[:, :t])
            query = self.query(q + pooled[:, t:])
        v = self.value(values[:, 0, :t])
        z = F.scaled_dot_product_attention(query.to(v)[:, None], key.to(v)[:, None],
                                           v[:, None], attn_mask=mask[:, None, None])
        return self.out(z[:, 0])
