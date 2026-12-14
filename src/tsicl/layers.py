"""Value embeddings, feed-forward layers and attention over tokens or channels."""

from __future__ import annotations

import math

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


class ScalarValueEncoding(nn.Module):
    """Scale-preserving embedding of `asinh`-compressed scalar values into `d_model`.

    Deliberately avoids LayerNorm so signal amplitude and sign are preserved cleanly.
    """

    def __init__(self, d_model: int, basis: nn.Linear) -> None:
        super().__init__()
        # Only the scalar basis is shared. Each role keeps its own linear path and readout.
        self.lin = nn.Linear(1, d_model)
        self.mlp = nn.Sequential(
            basis,
            nn.GELU(),
            nn.Linear(basis.out_features, d_model),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.lin(values) + self.mlp(values)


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


class MultiheadCrossAttention(nn.Module):
    """SDPA-backed multi-head cross-attention `(B, N_q, D) x (B, N_kv, D)` with optional continuous temporal bias."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.0,
        use_temporal_bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        # Learnable multi-scale Gaussian temporal affinity `-softplus(slope_h) * (t_q - t_kv)^2`:
        # spans from near-global (0.5) to sharp local (~200) across heads, breaking uniform-attention symmetry at step 0.
        self.temporal_log_slope: nn.Parameter | None = None
        if use_temporal_bias:
            init_slopes = torch.logspace(math.log10(0.5), math.log10(200.0), nhead, dtype=torch.float32)
            self.temporal_log_slope = nn.Parameter(init_slopes.log().view(1, nhead, 1, 1))

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
        q_coords: torch.Tensor | None = None,
        kv_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attend `q` `(B, N_q, D)` over `kv` `(B, N_kv, D)`.

        `kv_mask`: optional bool `(B, N_kv)` where `True` = valid key/value token.
        `q_coords`, `kv_coords`: optional `(B, N_q, 1)` and `(B, N_kv, 1)` coordinates for temporal bias.
        """
        B, Nq, D = q.shape
        Nkv = kv.shape[1]
        qh = self.q_proj(q).view(B, Nq, self.nhead, self.head_dim).transpose(1, 2)
        kvh = self.kv_proj(kv).view(B, Nkv, 2, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        kh, vh = kvh[0], kvh[1]

        attn_bias: torch.Tensor | None = None
        if self.temporal_log_slope is not None and q_coords is not None and kv_coords is not None:
            # Normalize by actual sequence span so multi-scale Gaussian slopes stay scale-invariant
            # across all sequence lengths (T=32 .. T=8192) on any grid_len.
            span = (kv_coords.float().amax(dim=1, keepdim=True) - kv_coords.float().amin(dim=1, keepdim=True)).clamp(
                min=1e-4
            )
            dt_norm = (q_coords.float() - kv_coords.float().transpose(1, 2)) / span  # (B, Nq, Nkv)
            slopes = self.temporal_log_slope.exp().clamp(max=1e4)  # (1, H, 1, 1)
            distance = dt_norm.square()
            if hasattr(self, "log_precision"):
                distance = distance * self.log_precision.clamp(-6, 6).exp()[None, :, None]
            if kv_mask is None:
                # The nearest anchor can be far outside the queried horizon.
                # Remove the row constant before rounding logits to BF16.
                distance = distance - distance.amin(dim=-1, keepdim=True)
            attn_bias = (-slopes * distance.unsqueeze(1)).to(qh.dtype)

        attn_mask: torch.Tensor | None = attn_bias
        if kv_mask is not None:
            safe_mask = safe_key_mask(kv_mask)
            if attn_bias is not None:
                attn_mask = attn_bias.masked_fill(~safe_mask[:, None, None, :], float("-inf"))
            else:
                attn_mask = safe_mask[:, None, None, :]

        out = F.scaled_dot_product_attention(
            qh,
            kh,
            vh,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out_proj(out.transpose(1, 2).reshape(B, Nq, D))


class PreNormCrossBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ff: int,
        dropout: float = 0.0,
        use_temporal_bias: bool = False,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = MultiheadCrossAttention(d_model, nhead, dropout=dropout, use_temporal_bias=use_temporal_bias)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
        q_coords: torch.Tensor | None = None,
        kv_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = q + self.attn(
            self.norm_q(q),
            self.norm_kv(kv),
            kv_mask=kv_mask,
            q_coords=q_coords,
            kv_coords=kv_coords,
        )
        q = q + self.ff(self.norm_ff(q))
        return q


def across_channels(x: torch.Tensor, channels: int) -> torch.Tensor:
    """Share a (B, T, D) tensor across channels in the same order as flattening (B, C)."""
    return x.unsqueeze(1).expand(-1, channels, -1, -1).flatten(0, 1)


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
