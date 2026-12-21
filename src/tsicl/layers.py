"""Feed-forward layers, attention blocks, and ordered quantile integration."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def signed_time_features(coords: torch.Tensor) -> torch.Tensor:
    """Signed linear + log-compressed time coordinates for past (<= 0) and future (> 0)."""
    a = coords.float()
    return torch.cat((a / 8192.0, a.sign() * torch.log1p(a.abs()) / 9.0), dim=-1)


def safe_key_mask(mask: torch.Tensor) -> torch.Tensor:
    """Keep a fallback key for empty rows so softmax never sees only -inf.

    The caller masks out missing channels after attention. Avoid branching
    on a device tensor, which would synchronize every attention layer.
    """
    first = mask[..., :1] | ~mask.any(dim=-1, keepdim=True)
    return torch.cat((first, mask[..., 1:]), dim=-1)


class RMSNorm(nn.Module):
    """RMSNorm casting its weight to input dtype so CUDA autocast uses the fused kernel."""

    def __init__(self, dim: int, eps: float | None = None) -> None:
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        # A single bias-free projection computes both halves of SiLU(gate) * value.
        self.fc1 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc1(x).chunk(2, dim=-1)
        x = F.silu(gate) * value
        if self.dropout > 0.0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.fc2(x)


class MultiheadCrossAttention(nn.Module):
    """SDPA-backed multi-head cross-attention `(B, N_q, D) x (B, N_kv, D)`."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.0,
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

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attend `q` `(B, N_q, D)` over `kv` `(B, N_kv, D)`.

        `kv_mask`: optional bool `(B, N_kv)` where `True` = valid key/value token.
        """
        B, Nq, D = q.shape
        Nkv = kv.shape[1]
        qh = self.q_proj(q).view(B, Nq, self.nhead, self.head_dim).transpose(1, 2)
        kvh = self.kv_proj(kv).view(B, Nkv, 2, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        kh, vh = kvh[0], kvh[1]

        attn_mask = None if kv_mask is None else safe_key_mask(kv_mask)[:, None, None, :]
        out = F.scaled_dot_product_attention(
            qh,
            kh,
            vh,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out_proj(out.transpose(1, 2).reshape(B, Nq, D))


class TemporalLatentDecoder(nn.Module):
    """Horizon-conditioned cross-attention over temporal anchor latents with Gaussian distance bias.

    The query at each horizon step is `query_bias + query_time_proj(phi(t_q))` where `phi` is the
    2D signed linear+log time coordinate. Algebraically factoring the content query collapses
    `(q_proj, k_proj)` into a constant `(D -> nhead)` score projection plus a rank-2 horizon-aware
    `(D -> 2*nhead)` score projection, while preserving `out_proj` folding into values for `H > 64`.
    """

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.score_proj = nn.Linear(d_model, nhead, bias=False)
        self.time_score_proj = nn.Linear(d_model, 2 * nhead, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.query_bias = nn.Parameter(torch.randn(d_model) * 0.2)
        self.query_time_proj = nn.Linear(2, d_model, bias=False)
        nn.init.normal_(self.time_score_proj.weight, std=0.02)
        nn.init.normal_(self.query_time_proj.weight, std=0.02)
        # Multi-scale Gaussian temporal affinity combining global span-normalized distance
        # with signed log-time distance so local/future anchors stay sharp even when T >> H.
        init_slopes = torch.logspace(math.log10(0.5), math.log10(200.0), nhead, dtype=torch.float32)
        self.temporal_log_slope = nn.Parameter(init_slopes.log().view(1, nhead, 1, 1))
        init_log_slopes = torch.logspace(math.log10(0.05), math.log10(4.0), nhead, dtype=torch.float32)
        self.temporal_log_slope_log = nn.Parameter(init_log_slopes.log().view(1, nhead, 1, 1))

    def forward(
        self,
        kv: torch.Tensor,
        q_coords: torch.Tensor,
        kv_coords: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode `(BK, H, D)` from pre-normalized temporal anchor latents `kv` `(BK, M, D)`."""
        bk, m, d = kv.shape
        h = q_coords.size(1)

        # Project score, time-score, and value from `kv` in one GEMM while keeping distinct weights.
        w_all = torch.cat(
            (self.score_proj.weight, self.time_score_proj.weight, self.v_proj.weight),
            dim=0,
        )
        proj = F.linear(kv, w_all)
        score_raw, time_raw, v_raw = proj.split((self.nhead, 2 * self.nhead, d), dim=-1)
        content = score_raw.transpose(1, 2).unsqueeze(2)  # (BK, nhead, 1, M)
        kv_time = time_raw.view(bk, m, self.nhead, 2).permute(0, 2, 3, 1)  # (BK, nhead, 2, M)
        v = v_raw.view(bk, m, self.nhead, self.head_dim).transpose(1, 2)  # (BK, nhead, M, hd)

        # Compute temporal features and distance bias on the minimal unique batch axis (1 on uniform grids, else B).
        q_uniform = q_coords.size(0) == 1 or q_coords.stride(0) == 0
        k_uniform = kv_coords.size(0) == 1 or kv_coords.stride(0) == 0
        if q_uniform and k_uniform:
            qc, kc = q_coords[:1].float(), kv_coords[:1].float()
            bt = 1
        else:
            bt = max(q_coords.size(0), kv_coords.size(0))
            qc = q_coords.expand(bt, -1, -1).float()
            kc = kv_coords.expand(bt, -1, -1).float()

        tf = signed_time_features(qc).to(content.dtype)  # (bt, H, 2)
        span = (kc.amax(dim=1, keepdim=True) - kc.amin(dim=1, keepdim=True)).clamp(min=1e-4)
        dist_lin = ((qc - kc.transpose(1, 2)) / span).square()
        q_log = qc.sign() * torch.log1p(qc.abs())
        k_log = kc.sign() * torch.log1p(kc.abs())
        dist_log = (q_log - k_log.transpose(1, 2)).square()
        slopes_lin = self.temporal_log_slope.exp().clamp(max=1e4)
        slopes_log = self.temporal_log_slope_log.exp().clamp(max=1e2)
        raw_bias = -(slopes_lin * dist_lin.unsqueeze(1) + slopes_log * dist_log.unsqueeze(1))
        # Remove the row max before rounding logits to BF16.
        bias = (raw_bias - raw_bias.amax(dim=-1, keepdim=True)).to(content.dtype)  # (bt, nhead, H, M)

        if bt == 1 or bt == bk:
            time_score = torch.matmul(tf[:, None], kv_time)  # (BK, nhead, H, M)
            logits = content + time_score + bias
        else:
            group = bk // bt
            time_score = torch.matmul(
                tf[:, None, None], kv_time.view(bt, group, self.nhead, 2, m)
            )
            logits = (
                content.view(bt, group, self.nhead, 1, m)
                + time_score
                + bias.unsqueeze(1)
            ).view(bk, self.nhead, h, m)

        if kv_mask is not None:
            logits = logits.masked_fill(~safe_key_mask(kv_mask)[:, None, None, :], float("-inf"))

        weights = F.softmax(logits, dim=-1, dtype=torch.float32).to(v.dtype)
        if self.training and self.dropout > 0.0:
            weights = F.dropout(weights, p=self.dropout, training=True)

        if h > 64 and self.nhead * m < d:
            w_o = self.out_proj.weight.view(d, self.nhead, self.head_dim)
            u = torch.einsum("bhmj,dhj->bhmd", v, w_o).reshape(bk, self.nhead * m, d)
            out = torch.bmm(weights.transpose(1, 2).reshape(bk, h, self.nhead * m), u)
        else:
            out = self.out_proj(torch.matmul(weights, v).transpose(1, 2).reshape(bk, h, d))

        q_residual = self.query_bias.to(out.dtype) + self.query_time_proj(tf.to(out.dtype))
        if bt == 1 or bt == bk:
            return out + q_residual
        group = bk // bt
        return (out.view(bt, group, h, d) + q_residual[:, None]).view(bk, h, d)


def ordered_quantiles(
    raw: torch.Tensor,
    anchor: int,
    spacing: float,
    *,
    offset: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate positive gaps outwards from the level closest to the median.

    Work in FP32 even under autocast. Scaling by the probability step keeps
    the initial spread comparable across grids with different resolutions.
    """
    raw = raw.float()
    center = raw[..., anchor : anchor + 1]
    if offset is not None:
        center = center + offset.float()
    lower = F.softplus(raw[..., :anchor]) * spacing
    upper = F.softplus(raw[..., anchor + 1 :]) * spacing
    left = center - lower.flip(-1).cumsum(-1).flip(-1)
    right = center + upper.cumsum(-1)
    return torch.cat((left, center, right), dim=-1)
