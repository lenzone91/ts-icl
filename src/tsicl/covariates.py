"""Attention over aligned channels in latent space and at prediction time."""

from torch import nn

from .layers import (
    FeedForward,
    MultiheadCrossAttention,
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
            keys = (
                None
                if valid is None
                else valid[:, None, :].expand(b, m, k).reshape(b * m, k)
            )
            update = self.channel_attn(x, keys).view(b, m, k, d).transpose(1, 2)
            if valid is not None:
                update = update * valid[:, 1:].any(dim=1)[:, None, None, None]
            z = z + update
        x = z.flatten(0, 1)
        z = z + self.latent_attn(x).view_as(z)
        return z + self.ff(self.ff_norm(z))


class HorizonRead(nn.Module):
    """At each query time read decoded covariates and their known values."""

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
        if valid is None:
            return target + self.attn(q, kv).view(b, h, d)
        keys = valid[:, 1:]
        mask = keys[:, None, :].expand(b, h, c).reshape(b * h, c)
        update = self.attn(q, kv, kv_mask=mask).view(b, h, d)
        return target + update.masked_fill(~keys.any(dim=1)[:, None, None], 0)
