"""Value embeddings, feed-forward layers and attention over tokens or channels."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_key_mask(mask: torch.Tensor) -> torch.Tensor:
    """Keep a fallback key for empty rows so softmax never sees only -inf.

    The caller masks out missing channels after attention. Avoid branching
    on a device tensor, which would synchronize every attention layer.
    """
    first = mask[..., :1] | ~mask.any(dim=-1, keepdim=True)
    return torch.cat((first, mask[..., 1:]), dim=-1)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        # A single projection computes both halves of SiLU(gate) * value.
        self.fc1 = nn.Linear(d_model, 2 * d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc1(x).chunk(2, dim=-1)
        x = F.silu(gate) * value
        if self.dropout > 0.0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.fc2(x)


def ordered_quantiles(raw: torch.Tensor, anchor: int, spacing: float) -> torch.Tensor:
    """Integrate positive gaps outwards from the level closest to the median.

    Work in FP32 even under autocast. Scaling by the probability step keeps
    the initial spread comparable across grids with different resolutions.
    """
    raw = raw.float()
    center = raw[..., anchor : anchor + 1]
    lower = F.softplus(raw[..., :anchor]) * spacing
    upper = F.softplus(raw[..., anchor + 1 :]) * spacing
    left = center - lower.flip(-1).cumsum(-1).flip(-1)
    right = center + upper.cumsum(-1)
    return torch.cat((left, center, right), dim=-1)


class ICLBlock(nn.Module):
    """Read each column, then let all timestamps query history alone."""

    def __init__(self, cfg):
        super().__init__()
        d, m = cfg.d_model, cfg.cell_dim
        self.heads = cfg.nhead
        self.dropout = cfg.dropout
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, m))
        self.read_out = nn.Linear(m, d, bias=False)
        self.temporal_norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff_norm = nn.LayerNorm(d)
        self.ff = FeedForward(d, cfg.d_ff, cfg.dropout)

    def _read(self, q, cache):
        # Flatten batch and time. Each column has exactly one query.
        key, value, mask = cache
        b, n, d = q.shape
        query = q.reshape(b * n, self.heads, 1, -1)
        read = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=safe_key_mask(mask)[:, None, None],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return (
            read.reshape(b * n, d)
            .masked_fill(~mask.any(-1, keepdim=True), 0)
            .view(b, n, d)
        )

    def forward(self, z, history, future, valid):
        b, n, d = z.shape
        a = valid.size(1)
        query = self.query(z)
        read = self._read(query[:, :a], history)
        if future is not None:
            read = torch.cat((read, self._read(query[:, a:], future)), 1)
            z = z + self.read_out(read)
        else:
            z = torch.cat((z[:, :a] + self.read_out(read), z[:, a:]), 1)

        qkv = self.qkv(self.temporal_norm(z)).view(b, n, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        update = F.scaled_dot_product_attention(
            q,
            k[:, :, :a],
            v[:, :, :a],
            attn_mask=safe_key_mask(valid)[:, None, None],
            dropout_p=self.dropout if self.training else 0.0,
        )
        z = z + self.out(update.transpose(1, 2).reshape(b, n, d))
        return z + self.ff(self.ff_norm(z))
