"""Exact rank-2 scalar value cross-attention contractions for TS-ICL V2 (`value_mode="unified"`).

In TS-ICL V2, every observed scalar value `s` (target or covariate) is embedded by
cross-attending `target_token` against `[y_encoder(s), sep_token[0], sep_token[1]]`,
followed by `cross_ff`. Since `LayerNorm(Linear(1, D)(s))` lies in a 2D subspace
`(r(s) * s, r(s))` plus a constant LayerNorm bias, pre-contracting `target_token`,
`sep_token`, and `y_encoder` through `CrossAttention` avoids materializing dense
`(M, 3, D)` key/value tensors while remaining mathematically exact (forward and backward).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..encoder.blocks.attention import CrossAttention
from ..encoder.blocks.utils import PreNormCross

Triple = tuple[Tensor, Tensor, Tensor]


def prepare_rank2_unified_weights(
    cross_attn: PreNormCross[CrossAttention],
    target_token: Tensor,
    sep_token: Tensor,
    y_encoder: nn.Linear,
    dtype_m: torch.dtype,
) -> tuple[Triple, Triple, Tensor, Tensor, Tensor, Tensor]:
    """Pre-contract per-head cross-attention weights in FP32, then cast GEMM matrices to `dtype_m`.

    Returns `(y_quad, y_ck, s_sep, m_obs, m_sep, base_bias)`.
    """
    assert cross_attn.norm_k is not None and cross_attn.norm_v is not None
    assert cross_attn.norm_k.eps == cross_attn.norm_v.eps
    attn = cross_attn.fn
    h = attn.heads
    d_head = attn.to_q.out_features // h
    num_sep = sep_token.shape[0]

    with torch.autocast(device_type=target_token.device.type, enabled=False):
        q1 = attn.to_q(cross_attn.norm(target_token.unsqueeze(0))).view(h, d_head) * (d_head ** -0.5)
        w_k = attn.to_k.weight.view(h, d_head, -1)
        w_kq = torch.einsum("hd,hde->he", q1, w_k)
        w_out_h = attn.to_out.weight.view(-1, h, d_head)

        # Scalar `y_encoder(s) -> norm_k / norm_v` rank-2 basis + shared LayerNorm bias term:
        w = y_encoder.weight.squeeze(-1)  # (D,)
        b = y_encoder.bias                # (D,)
        u0 = w - w.mean()
        b0 = b - b.mean()
        y_quad: Triple = ((u0 * u0).mean(), (u0 * b0).mean(), (b0 * b0).mean())

        gk, bk = cross_attn.norm_k.weight, cross_attn.norm_k.bias
        gv, bv = cross_attn.norm_v.weight, cross_attn.norm_v.bias
        y_ck: Triple = (w_kq @ (gk * u0), w_kq @ (gk * b0), w_kq @ bk)

        p1 = (attn.to_v.weight @ (gv * u0)).view(h, d_head)
        p2 = (attn.to_v.weight @ (gv * b0)).view(h, d_head)
        p3 = (attn.to_v.weight @ bv).view(h, d_head)
        qy1 = torch.einsum("ohd,hd->ho", w_out_h, p1)
        qy2 = torch.einsum("ohd,hd->ho", w_out_h, p2)
        q3 = torch.einsum("ohd,hd->ho", w_out_h, p3)

        # Separator tokens (typically 2):
        sep = sep_token.unsqueeze(0)
        k_sep = attn.to_k(cross_attn.norm_k(sep)).view(1, num_sep, h, d_head)
        v_sep = attn.to_v(cross_attn.norm_v(sep)).view(num_sep, h, d_head)
        s_sep = (k_sep * q1.view(1, 1, h, d_head)).sum(dim=-1)  # (1, num_sep, H)
        q_seps = [torch.einsum("ohd,hd->ho", w_out_h, v_sep[i]) for i in range(num_sep)]

        base = target_token.squeeze(0)
        if attn.to_out.bias is not None:
            base = base + attn.to_out.bias
        base_bias = base.to(dtype_m)

        m_obs = torch.cat([qy1, qy2, q3, *q_seps], dim=0).t().contiguous().to(dtype_m)
        m_sep = torch.cat(q_seps, dim=0).t().contiguous().to(dtype_m)

    return y_quad, y_ck, s_sep, m_obs, m_sep, base_bias


def rank2_fuse_scalars(
    cross_ff: nn.Module,
    v_obs: Tensor,
    y_quad: Triple,
    y_ck: Triple,
    s_sep: Tensor,
    m_obs: Tensor,
    base_bias: Tensor,
    eps_k: float,
) -> Tensor:
    """Embed 1D observed scalars `v_obs` `(M,)` via exact rank-2 cross-attention + `cross_ff` -> `(M, D)`."""
    m = v_obs.shape[0]
    s = v_obs.float()
    a_q, b_q, c_q = y_quad
    r = torch.rsqrt((s * s) * a_q + (2.0 * s) * b_q + (c_q + eps_k))
    a = r * s
    sc_y = (a.unsqueeze(-1) * y_ck[0] + r.unsqueeze(-1) * y_ck[1] + y_ck[2]).unsqueeze(1)  # (M, 1, H)

    w = torch.cat([sc_y, s_sep.expand(m, -1, -1)], dim=1).softmax(dim=1, dtype=torch.float32)  # (M, 1 + num_sep, H)
    w0 = w[:, 0]
    sep_weights = [w[:, i] for i in range(1, w.shape[1])]
    coeffs = torch.cat([w0 * a.unsqueeze(-1), w0 * r.unsqueeze(-1), w0, *sep_weights], dim=-1)

    x = F.linear(coeffs.to(m_obs.dtype), m_obs, base_bias)
    return x + cross_ff(x)


def rank2_unknown_target(
    cross_ff: nn.Module,
    s_sep: Tensor,
    m_sep: Tensor,
    base_bias: Tensor,
) -> Tensor:
    """Compute the `(D,)` embedding of an unknown target value (attending solely to `sep_token`)."""
    w_sep = s_sep.softmax(dim=1, dtype=torch.float32)
    c_sep = torch.cat([w_sep[:, i] for i in range(w_sep.shape[1])], dim=-1).to(m_sep.dtype)
    x = F.linear(c_sep, m_sep, base_bias)
    return (x + cross_ff(x)).squeeze(0)
