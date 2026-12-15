"""Attention over aligned channels in latent space and at prediction time."""

import torch
from torch import nn
from torch.nn import functional as F

from ..layers import (
    MultiheadCrossAttention,
    PreNormCrossBlock,
    across_channels,
)


class ValueMemory(nn.Module):
    """Compress each segment independently, then read both in one attention per covariate."""

    def __init__(self, d_model, nhead, d_ff, dropout):
        super().__init__()
        self.past = nn.Parameter(torch.randn(1, 32, d_model) * 0.05)
        self.future = nn.Parameter(torch.randn(1, 16, d_model) * 0.05)
        self.segment = nn.Parameter(torch.randn(2, d_model) * 0.2)
        self.encode = PreNormCrossBlock(
            d_model, nhead, d_ff, dropout, use_temporal_bias=True
        )
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_memory = nn.LayerNorm(d_model)
        self.read = MultiheadCrossAttention(d_model, nhead, dropout)

    def _compress(self, values, observed, time, steps, latents, role):
        # Anchor in physical time, independent of query ordering and padding in other channels.
        b, c = values.shape[:2]
        start = steps.amin(dim=1, keepdim=True)
        span = steps.amax(dim=1, keepdim=True) - start
        fraction = torch.linspace(0, 1, latents.size(1), device=steps.device)
        anchors = start + span * fraction.view(1, -1, 1)
        mask = observed.flatten(0, 1)
        memory = self.encode(
            latents.expand(b * c, -1, -1),
            (values + time[:, None]).flatten(0, 1),
            kv_mask=mask,
            q_coords=across_channels(anchors, c),
            kv_coords=across_channels(steps, c),
        )
        return memory + role, mask.any(-1, keepdim=True).expand(-1, latents.size(1))

    def forward(self, target, values, observed, time, steps, length):
        b, c = values.shape[:2]
        memory, mask = self._compress(
            values[:, :, :length],
            observed[:, :, :length],
            time[:, :length],
            steps[:, :length],
            self.past,
            self.segment[0],
        )
        if values.size(2) > length:
            future, known = self._compress(
                values[:, :, length:],
                observed[:, :, length:],
                time[:, length:],
                steps[:, length:],
                self.future,
                self.segment[1],
            )
            memory = torch.cat((memory, future), dim=1)
            mask = torch.cat((mask, known), dim=1)

        queries = across_channels(self.norm_q(target), c)
        read = self.read(queries, self.norm_memory(memory), kv_mask=mask)
        return read.masked_fill(~mask.any(-1)[:, None, None], 0).unflatten(0, (b, c))


class Retrieval(nn.Module):
    def __init__(self, d, periodic):
        super().__init__()
        self.periodic = periodic
        self.out = nn.Linear(16, d, bias=False)
        self.value = nn.Linear(d, 16)
        if periodic:
            self.register_buffer(
                "omega",
                2
                * torch.pi
                / torch.tensor([2.0, 7.0, 12.0, 24.0, 48.0, 168.0, 365.0, 720.0]),
            )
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
            query = self.query(q if pooled.size(1) == t else q + pooled[:, t:])
        v = self.value(values[:, 0, :t])
        z = F.scaled_dot_product_attention(
            query.to(v)[:, None],
            key.to(v)[:, None],
            v[:, None],
            attn_mask=mask[:, None, None],
        )
        return self.out(z[:, 0])
