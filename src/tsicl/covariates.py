"""Attention over aligned channels in latent space and at prediction time."""

import torch
from torch import nn

from .layers import (
    FeedForward,
    MultiheadCrossAttention,
    PreNormCrossBlock,
    across_channels,
)


class SelfAttention(nn.Module):
    """Project Q, K and V in one GEMM for either axis of the latent grid."""

    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.nhead = nhead
        self.dropout = dropout

    def forward(self, x, valid=None):
        b, n, d = x.shape
        packed = self.qkv(self.norm(x)).view(b, n, 3, self.nhead, d // self.nhead)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind()
        y = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None if valid is None else valid[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(b, n, d))


class ChannelBlock(nn.Module):
    """Mix variables at each latent position, then latents within each variable."""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float):
        super().__init__()
        self.channel_attn = SelfAttention(d_model, nhead, dropout)
        self.latent_attn = SelfAttention(d_model, nhead, dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, z, valid):
        b, k, m, d = z.shape
        if k > 1:
            # Target is always a valid key. A sample with no usable covariates
            # must follow the same path as an individually forecast univariate.
            x = z.transpose(1, 2).reshape(b * m, k, d)
            keys = valid[:, None, :].expand(b, m, k).reshape(b * m, k)
            update = self.channel_attn(x, keys).view(b, m, k, d).transpose(1, 2)
            z = z + update * valid[:, 1:].any(dim=1)[:, None, None, None]
        x = z.flatten(0, 1)
        z = z + self.latent_attn(x).view_as(z)
        return z + self.ff(self.ff_norm(z))


class ValueMemory(nn.Module):
    """Compress each segment independently, then read both in one attention per covariate."""

    def __init__(self, d_model, nhead, d_ff, dropout):
        super().__init__()
        self.past = nn.Parameter(torch.randn(1, 32, d_model) * 0.05)
        self.future = nn.Parameter(torch.randn(1, 16, d_model) * 0.05)
        self.segment = nn.Parameter(torch.randn(2, d_model) * 0.2)
        self.encode = PreNormCrossBlock(d_model, nhead, d_ff, dropout, use_temporal_bias=True)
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


class HorizonRead(nn.Module):
    """At each query time read decoded covariates and their temporal reads."""

    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = MultiheadCrossAttention(d_model, nhead, dropout)

    def forward(self, decoded, valid, temporal):
        target = decoded[:, 0]
        if decoded.size(1) == 1:
            return target
        cov = decoded[:, 1:] + temporal
        b, c, h, d = cov.shape
        # Fold horizon into batch: the only attention axis is the channel axis.
        kv = self.norm_kv(cov.transpose(1, 2).reshape(b * h, c, d))
        q = self.norm_q(target).reshape(b * h, 1, d)
        keys = valid[:, 1:]
        mask = keys[:, None, :].expand(b, h, c).reshape(b * h, c)
        update = self.attn(q, kv, kv_mask=mask).view(b, h, d)
        return target + update.masked_fill(~keys.any(dim=1)[:, None, None], 0)
