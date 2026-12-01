"""Exact rank-2 scalar value cross-attention contractions for `PerceiverEncoder`.

For a scalar value `s` passed through `lift_values (1 -> D) -> LayerNorm -> to_v -> to_out`,
the normalized lifted value lies in the 2D subspace spanned by `(r(s)*s, r(s))` plus a
constant bias, where `r(s) = rsqrt(a*s^2 + 2*b*s + c + eps)`. Pre-contracting the downstream
linear maps into per-head basis vectors avoids materializing dense `(B*C, T, D)` value tensors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CrossAttention, _sdpa
from .utils import PreNormCross


def _val_rank2_params(
    lift_values: nn.Linear,
    cross_attn: PreNormCross[CrossAttention],
    d: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-contract `lift_values -> norm_v -> to_v -> to_out` into rank-2 + constant head factors."""
    assert cross_attn.norm_v is not None
    attn = cross_attn.fn
    h = attn.heads
    d_head = attn.to_q.out_features // h
    norm_v = cross_attn.norm_v

    with torch.autocast(device_type=lift_values.weight.device.type, enabled=False):
        w = lift_values.weight.squeeze(-1)
        bias = lift_values.bias
        u0 = w - w.mean()
        b0 = bias - bias.mean()
        quad_a = (u0 * u0).mean()
        quad_b = (u0 * b0).mean()
        quad_c = (b0 * b0).mean()
        gv, bv = norm_v.weight, norm_v.bias
        p1 = (attn.to_v.weight @ (gv * u0)).view(h, d_head)
        p2 = (attn.to_v.weight @ (gv * b0)).view(h, d_head)
        p3 = (attn.to_v.weight @ bv).view(h, d_head)
        w_out_h = attn.to_out.weight.view(d, h, d_head)
        q1_out = torch.einsum("ohd,hd->ho", w_out_h, p1)
        q2_out = torch.einsum("ohd,hd->ho", w_out_h, p2)
        q3_out = torch.einsum("ohd,hd->o", w_out_h, p3) + attn.to_out.bias
        eps_v = norm_v.eps

    return quad_a, quad_b, quad_c, eps_v, q1_out, q2_out, q3_out


def _project_shared_group(
    attn_w_slice: torch.Tensor,
    ab_group: torch.Tensor,
    q1_d: torch.Tensor,
    q2_d: torch.Tensor,
    q3_d: torch.Tensor,
) -> torch.Tensor:
    """Apply shared attention weights `(H, M, T)` to scalar basis `ab_group` `(N, T, 2)` -> `(N, M, D)`."""
    h, m, t = attn_w_slice.shape
    n = ab_group.shape[0]
    ab_t = ab_group.permute(1, 0, 2).reshape(t, 2 * n)
    c12 = (attn_w_slice.reshape(h * m, t) @ ab_t).view(h, m, n, 2)
    return c12[..., 0].permute(2, 1, 0) @ q1_d + c12[..., 1].permute(2, 1, 0) @ q2_d + q3_d


def val_xattn_rank2_shared(
    lift_values: nn.Linear,
    cross_attn: PreNormCross[CrossAttention],
    x_unique: torch.Tensor,
    k_unique: torch.Tensor,
    series_all: torch.Tensor,
    mask_unique: torch.Tensor | None,
    b: int,
    c: int,
) -> torch.Tensor:
    """Exact rank-2 + shared-QK value cross-attention when all batch/channel grids match."""
    assert cross_attn.norm_k is not None
    attn = cross_attn.fn
    h = attn.heads
    d_head = attn.to_q.out_features // h
    u, m, d = x_unique.shape
    t = k_unique.shape[1]

    quad_a, quad_b, quad_c, eps_v, q1_out, q2_out, q3_out = _val_rank2_params(lift_values, cross_attn, d)

    q_u = attn.to_q(cross_attn.norm(x_unique)).view(u, m, h, d_head).permute(0, 2, 1, 3)
    k_u = attn.to_k(cross_attn.norm_k(k_unique)).view(u, t, h, d_head).permute(0, 2, 3, 1)
    logits = torch.matmul(q_u, k_u) * (d_head ** -0.5)
    if mask_unique is not None:
        m_bool = mask_unique.bool().view(u, 1, 1, t)
        valid = m_bool.any(dim=-1, keepdim=True)
        logits = logits.masked_fill(~(m_bool | ~valid), float("-inf"))
        attn_w = logits.softmax(dim=-1, dtype=torch.float32).to(q_u.dtype) * valid
    else:
        attn_w = logits.softmax(dim=-1, dtype=torch.float32).to(q_u.dtype)

    s = series_all.squeeze(-1).float()
    r = torch.rsqrt((s * s) * quad_a + (2.0 * s) * quad_b + (quad_c + eps_v))
    ab = torch.stack([r * s, r], dim=-1).to(attn_w.dtype)

    dtype_w = attn_w.dtype
    q1_d, q2_d, q3_d = q1_out.to(dtype_w), q2_out.to(dtype_w), q3_out.to(dtype_w)

    if u == 1:
        out = _project_shared_group(attn_w[0], ab, q1_d, q2_d, q3_d)
        if mask_unique is not None:
            out = out * mask_unique[0].any()
        return out + x_unique.expand(b, -1, -1)

    ab_3d = ab.view(b, c, t, 2)
    out_tgt = _project_shared_group(attn_w[0], ab_3d[:, 0], q1_d, q2_d, q3_d)
    out_cov = _project_shared_group(attn_w[1], ab_3d[:, 1:].reshape(b * (c - 1), t, 2), q1_d, q2_d, q3_d)

    if mask_unique is not None:
        out_tgt = out_tgt * mask_unique[0].any()
        out_cov = out_cov * mask_unique[1].any()

    out_tgt = (out_tgt + x_unique[0]).unsqueeze(1)
    out_cov = out_cov.view(b, c - 1, m, d) + x_unique[1]
    return torch.cat([out_tgt, out_cov], dim=1).reshape(b * c, m, d)


def val_xattn_rank2_irregular(
    lift_values: nn.Linear,
    cross_attn: PreNormCross[CrossAttention],
    x: torch.Tensor,
    k: torch.Tensor,
    series_all: torch.Tensor,
    mask: torch.Tensor | None,
    training: bool,
) -> torch.Tensor:
    """Exact rank-2 value cross-attention for irregular grids or per-sample masks (imputation, NaN covars)."""
    assert cross_attn.norm_k is not None
    attn = cross_attn.fn
    h = attn.heads
    d_head = attn.to_q.out_features // h
    d = x.shape[-1]

    quad_a, quad_b, quad_c, eps_v, q1_out, q2_out, q3_out = _val_rank2_params(lift_values, cross_attn, d)

    s = series_all.squeeze(-1).float()
    r = torch.rsqrt((s * s) * quad_a + (2.0 * s) * quad_b + (quad_c + eps_v))
    ab = torch.stack([r * s, r], dim=-1)  # (N, T, 2)

    q = attn.to_q(cross_attn.norm(x)).unflatten(-1, (h, d_head)).transpose(1, 2)
    k_proj = attn.to_k(cross_attn.norm_k(k)).unflatten(-1, (h, d_head)).transpose(1, 2)

    # Keep D_v == D_k for unmasked FP16/BF16 training so SDPA uses FlashAttention-2 backward;
    # otherwise pad to width 8 for minimal memory with mem-efficient SDPA.
    v_width = d_head if (mask is None and training and q.dtype in (torch.float16, torch.bfloat16)) else min(d_head, 8)
    v_pad = F.pad(ab.to(q.dtype), (0, v_width - 2))[:, None].expand(-1, h, -1, -1)

    pooled = _sdpa(q, k_proj, v_pad, mask=mask, dropout_p=0.0)[..., :2].transpose(1, 2)  # (N, M, H, 2)
    q1_d, q2_d, q3_d = q1_out.to(pooled.dtype), q2_out.to(pooled.dtype), q3_out.to(pooled.dtype)
    out = pooled[..., 0] @ q1_d + pooled[..., 1] @ q2_d + q3_d
    if mask is not None:
        valid_rows = mask.bool().reshape(mask.shape[0], -1).any(dim=-1)
        out = out * valid_rows.view(-1, 1, 1)
    return out + x
