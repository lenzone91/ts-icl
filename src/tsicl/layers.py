"""Value embeddings, feed-forward layers and attention over tokens or channels."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScalarValueEncoding(nn.Module):
    """Scale-preserving embedding of `asinh`-compressed scalar values into `d_model`.

    Deliberately avoids LayerNorm so signal amplitude and sign are preserved cleanly.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.lin = nn.Linear(1, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.lin(values) + self.mlp(values)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc1(x))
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
            attn_bias = (-slopes * dt_norm.pow(2).unsqueeze(1)).to(qh.dtype)  # (B, H, Nq, Nkv)

        attn_mask: torch.Tensor | None = attn_bias
        if kv_mask is not None and not kv_mask.all():
            safe_mask = kv_mask
            all_false = ~safe_mask.any(dim=1, keepdim=True)
            if all_false.any():
                safe_mask = safe_mask.clone()
                safe_mask[:, :1] = safe_mask[:, :1] | all_false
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
        q = q + self.attn(self.norm_q(q), self.norm_kv(kv), kv_mask=kv_mask, q_coords=q_coords, kv_coords=kv_coords)
        q = q + self.ff(self.norm_ff(q))
        return q


class PreNormSelfBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_mask = None
        if key_mask is not None and not key_mask.all():
            safe = key_mask
            all_false = ~safe.any(dim=1, keepdim=True)
            if all_false.any():
                safe = safe.clone()
                safe[:, :1] = safe[:, :1] | all_false
            attn_mask = safe[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, N, D))
        x = x + self.ff(self.norm2(x))
        return x


class VariableAttention2D(nn.Module):
    """Mix channels independently at each latent position or forecast step."""

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def forward(
        self,
        z: torch.Tensor,
        target_only: bool = False,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply inter-variate attention over `(B, K, M, D)` -> `(B, K, M, D)` (or `(B, 1, M, D)` if `target_only`).

        `kv_mask`: optional bool `(B, K, M)` where `True` = valid channel token at position `m`.
        """
        B, K, M, D = z.shape
        x = z.permute(0, 2, 1, 3).reshape(B * M, K, D)  # (N, K, D)
        h = self.norm(x)
        N = B * M

        attn_mask: torch.Tensor | None = None
        if kv_mask is not None and not kv_mask.all():
            m_flat = kv_mask.permute(0, 2, 1).reshape(N, K)  # (N, K)
            all_false = ~m_flat.any(dim=1, keepdim=True)
            if all_false.any():
                m_flat = m_flat.clone()
                m_flat[:, :1] = m_flat[:, :1] | all_false
            attn_mask = m_flat[:, None, None, :]

        scale = self.head_dim**-0.5

        if target_only:
            w_q, w_kv = self.in_proj.weight.split([D, 2 * D], dim=0)
            q = F.linear(h[:, :1], w_q).view(N, 1, self.nhead, self.head_dim).transpose(1, 2)
            k, v = F.linear(h, w_kv).view(N, K, 2, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        else:
            q, k, v = self.in_proj(h).view(N, K, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)

        # Many short channel sequences can require a large SDPA workspace.
        if K <= 64:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
            if self.dropout > 0.0 and self.training:
                attn = F.dropout(attn, p=self.dropout, training=True)
            out = torch.matmul(attn, v)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
            )
        queries = q.shape[2]  # Only channel zero is queried in the final fusion.
        y = x[:, :queries] + self.out_proj(out.transpose(1, 2).reshape(N, queries, D))
        return y.view(B, M, queries, D).permute(0, 2, 1, 3)


def across_channels(x: torch.Tensor, channels: int) -> torch.Tensor:
    """Share a (B, T, D) tensor across channels in the same order as flattening (B, C)."""
    return x.unsqueeze(1).expand(-1, channels, -1, -1).flatten(0, 1)
