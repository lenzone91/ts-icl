"""Attention over aligned channels in latent space and at prediction time."""

import torch
from torch import nn
from torch.nn import functional as F

from .layers import (
    FeedForward,
    MultiheadCrossAttention,
    RMSNorm,
    safe_key_mask,
)


class SelfAttention(nn.Module):
    """Project Q, K and V in one GEMM for either axis of the latent grid."""

    def __init__(self, d_model: int, nhead: int, dropout: float) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.nhead = nhead
        self.dropout = dropout

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        packed = self.qkv(self.norm(x)).view(b, n, 3, self.nhead, d // self.nhead)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None if valid is None else valid[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(b, n, d))

    def forward_channels(self, z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Attend across the channel axis `k` without copying `z` or `valid` across `m`."""
        b, k, m, d = z.shape
        hd = d // self.nhead
        packed = self.qkv(self.norm(z)).view(b, k, m, 3, self.nhead, hd)
        q, kk, v = (
            packed.permute(3, 0, 2, 4, 1, 5)
            .reshape(3, b, m * self.nhead, k, hd)
            .unbind()
        )
        y = F.scaled_dot_product_attention(
            q,
            kk,
            v,
            attn_mask=valid[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(
            y.view(b, m, self.nhead, k, hd).permute(0, 3, 1, 2, 4).reshape(b, k, m, d)
        )


class ChannelBlock(nn.Module):
    """Optionally mix variables at each latent position, then mix latents within each variable."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ff: int,
        dropout: float,
        *,
        mix_channels: bool = True,
    ) -> None:
        super().__init__()
        self.channel_attn = SelfAttention(d_model, nhead, dropout) if mix_channels else None
        self.latent_attn = SelfAttention(d_model, nhead, dropout)
        self.ff_norm = RMSNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(
        self,
        z: torch.Tensor,
        valid: torch.Tensor,
        has_cov: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.channel_attn is not None and z.size(1) > 1:
            # Target is always a valid key. A sample with no usable covariates
            # must follow the same path as an individually forecast univariate.
            if has_cov is None:
                has_cov = valid[:, 1:].any(dim=1)
            update = self.channel_attn.forward_channels(z, valid)
            z = z + update * has_cov[:, None, None, None]
        x = z.flatten(0, 1)
        z = z + self.latent_attn(x).view_as(z)
        return z + self.ff(self.ff_norm(z))


class HorizonRead(nn.Module):
    """At each query time read decoded covariates and their known values."""

    def __init__(self, d_model: int, nhead: int, dropout: float) -> None:
        super().__init__()
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.attn = MultiheadCrossAttention(d_model, nhead, dropout)

    def forward(
        self,
        decoded: torch.Tensor,
        valid: torch.Tensor,
        temporal: torch.Tensor | int,
        has_cov: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target = decoded[:, 0]
        if decoded.size(1) == 1:
            return target
        cov = decoded[:, 1:] + temporal
        b, c, h, d = cov.shape
        keys = valid[:, 1:]
        if has_cov is None:
            has_cov = keys.any(dim=1)

        # With a single covariate channel, softmax([score]) == 1 identically.
        if c == 1 and not (self.training and self.attn.dropout > 0.0):
            v = F.linear(self.norm_kv(cov[:, 0]), self.attn.kv_proj.weight[d:])
            update = self.attn.out_proj(v)
            return target + update.masked_fill(~has_cov[:, None, None], 0)

        # Fold horizon into the head axis so neither `cov` nor `keys` is copied across `h`.
        nhead, hd = self.attn.nhead, self.attn.head_dim
        qh = self.attn.q_proj(self.norm_q(target)).view(b, h * nhead, 1, hd)
        kvh = self.attn.kv_proj(self.norm_kv(cov)).view(b, c, h, 2, nhead, hd)
        kh, vh = kvh.permute(3, 0, 2, 4, 1, 5).reshape(2, b, h * nhead, c, hd).unbind()
        safe = safe_key_mask(keys)[:, None, None, :]
        out = F.scaled_dot_product_attention(
            qh,
            kh,
            vh,
            attn_mask=safe,
            dropout_p=self.attn.dropout if self.training else 0.0,
        )
        update = self.attn.out_proj(out.reshape(b, h, d))
        return target + update.masked_fill(~has_cov[:, None, None], 0)
