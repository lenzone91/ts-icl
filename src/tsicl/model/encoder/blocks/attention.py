from typing import Optional

from einops import rearrange
import torch
import torch.nn as nn
from torch.nn import functional as F


_SDPA_MAX_BATCH = 32_768


def _sdpa_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Run `F.scaled_dot_product_attention`, splitting dim 0 above CUDA's grid cap (`_SDPA_MAX_BATCH`)."""
    batch = q.shape[0]
    if batch <= _SDPA_MAX_BATCH:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)

    chunks = []
    for start in range(0, batch, _SDPA_MAX_BATCH):
        stop = start + _SDPA_MAX_BATCH
        k_part = k[start:stop] if k.shape[0] == batch else k
        v_part = v[start:stop] if v.shape[0] == batch else v
        m_part = attn_mask[start:stop] if (attn_mask is not None and attn_mask.shape[0] == batch) else attn_mask
        chunks.append(F.scaled_dot_product_attention(q[start:stop], k_part, v_part, attn_mask=m_part, dropout_p=dropout_p))
    return torch.cat(chunks, dim=0)


def _sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """q: (B, H, N_q, D), k/v: (B, H, N_kv, D), mask: bool (B, N_kv) or (B, N_kv, 1) with True = keep."""
    if mask is None:
        return _sdpa_chunked(q, k, v, dropout_p=dropout_p)
    # Reshape (B, ...) -> (B, 1, 1, N_kv) to broadcast across heads H and queries N_q:
    attn_mask = mask.bool().reshape(mask.shape[0], 1, 1, -1)
    # Guard fully-masked rows (e.g. all-NaN covariate channel) to prevent NaN from softmax(-inf):
    valid_rows = attn_mask.any(dim=-1, keepdim=True)
    safe_mask = attn_mask | ~valid_rows
    out = _sdpa_chunked(q, k, v, attn_mask=safe_mask, dropout_p=dropout_p)
    return out * valid_rows


class FeedForward(nn.Module):
    """A two-layer MLP with GELU intermediate activation (`dim -> dim * mult -> dim`)."""

    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttention(nn.Module):
    """Multi-head cross-attention with separate query, key, and value projections."""

    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        value_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        out_bias: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        query_dim : int
            Input dimension of the queries (also the output dimension).
        key_dim : int
            Input dimension of the keys.
        value_dim : int
            Input dimension of the values.
        heads : int, default=8
            Number of attention heads.
        dim_head : int, default=64
            Per-head dimension (`inner_dim = heads * dim_head`).
        dropout : float, default=0.0
            Attention and residual dropout probability.
        out_bias : bool, default=True
            Whether to include a bias term on the output projection `to_out`.
        """
        super().__init__()

        inner_dim = dim_head * heads
        self.heads = heads

        # Separate input projections for arbitrary (Q, K, V) dimensions:
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(key_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(value_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim, bias=out_bias)

        self.dropout = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply multi-head cross-attention over `(x, k, v)` with optional key/value mask."""
        q, k, v = self.to_q(x), self.to_k(k), self.to_v(v)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))
        out = _sdpa(q, k, v, mask=mask, dropout_p=self.dropout if self.training else 0.0)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.resid_drop(self.to_out(out))
        # Zero out outputs (incl. to_out.bias) for fully-masked rows (e.g. all-NaN channels):
        if mask is not None:
            valid_rows = mask.bool().reshape(mask.shape[0], -1).any(dim=-1)
            out = out * valid_rows.view(-1, 1, 1)
        return out


class Attention(nn.Module):
    """Multi-head self-attention or cross-attention supporting arbitrary query axes `(B, ..., D)`.

    Handles both standard 3D queries `(B, N_q, D)` and multi-scale 4D queries `(B, T, S, D)`
    (such as `PerceiverEncoder.decoder_cross_attn` across `S` Fourier frequency bands): all
    non-batch query axes are flattened into a single SDPA query dimension and restored before
    `to_out`. Deduplicates `to_q` across the batch when queries are broadcast (`stride(0) == 0`).
    """

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        out_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
    ) -> None:
        """
        Parameters
        ----------
        query_dim : int
            Input dimension of the queries.
        context_dim : int, optional
            Input dimension of `context` for K/V projections; defaults to `query_dim` (self-attention).
        out_dim : int, optional
            Output dimension after `to_out`; defaults to `query_dim`.
        heads : int, default=8
            Number of attention heads.
        dim_head : int, default=64
            Per-head dimension (`inner_dim = heads * dim_head`).
        dropout : float, default=0.0
            Attention and residual dropout probability.
        """
        super().__init__()

        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head

        # Linear projections (joint K/V projection from context):
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim if context_dim is not None else query_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, out_dim if out_dim is not None else query_dim)

        self.dropout = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply multi-head attention over queries `x` `(B, ..., query_dim)` and optional `context`."""
        context = context if context is not None else x
        b = x.shape[0]
        orig_query_shape = x.shape[:-1]  # (B, N_q) for 3D or (B, T, S) for multi-scale 4D queries

        # Project queries; deduplicate across batch when all samples share the same query grid:
        if b > 1 and x.stride(0) == 0:
            q = (
                self.to_q(x[:1])
                .reshape(1, -1, self.heads, self.dim_head)
                .transpose(1, 2)
                .expand(b, -1, -1, -1)
            )
        else:
            q = self.to_q(x).reshape(b, -1, self.heads, self.dim_head).transpose(1, 2)

        # Project keys and values jointly from context:
        k, v = self.to_kv(context).chunk(2, dim=-1)
        k = k.reshape(b, -1, self.heads, self.dim_head).transpose(1, 2)
        v = v.reshape(b, -1, self.heads, self.dim_head).transpose(1, 2)

        # Run SDPA over flattened query tokens, then restore original query axes (e.g. (B, T, S)):
        out = _sdpa(q, k, v, mask=mask, dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).reshape(*orig_query_shape, -1)
        out = self.resid_drop(self.to_out(out))

        # Zero out outputs (incl. to_out.bias) for fully-masked rows (e.g. all-NaN channels):
        if mask is not None:
            valid_rows = mask.bool().reshape(mask.shape[0], -1).any(dim=-1)
            out = out * valid_rows.view(-1, *([1] * (out.ndim - 1)))
        return out
