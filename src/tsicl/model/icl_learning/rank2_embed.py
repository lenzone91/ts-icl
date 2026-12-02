"""Exact rank-2 scalar value/covariate cross-attention contractions for `ICLearningCrossAttn`.

For any scalar `s` passed through `Linear(1, D) -> LayerNorm`, the normalized vector lies in a
2D subspace `(r(s) * s, r(s))` plus a constant LayerNorm bias. Pre-contracting `target_token`,
`sep_token`, `y_encoder`, and `cov_encoder` through `CrossAttention` avoids materializing
`(B * T, C, D)` intermediate tensors while remaining mathematically exact (forward and backward).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..encoder.blocks.attention import CrossAttention
from ..encoder.blocks.utils import PreNormCross

Triple = tuple[Tensor, Tensor, Tensor]


def _rank2_linear1d_params(
    linear1d: nn.Linear,
    norm_k: nn.LayerNorm,
    norm_v: nn.LayerNorm,
    w_kq: Tensor,
    to_v_w: Tensor,
    w_out_h: Tensor,
    ck3: Tensor,
) -> tuple[Triple, Triple, tuple[Tensor, Tensor]]:
    """Pre-contract a scalar `nn.Linear(1, D)` through `norm_k -> q1·to_k` and `norm_v -> to_v -> to_out`.

    For any scalar `s`, `LayerNorm(s * w + b) = (r(s) * s) * (g * u0) + r(s) * (g * b0) + beta`,
    where `r(s) = rsqrt(A * s^2 + 2 * B * s + C + eps)`. The constant `beta` contribution is
    shared across `y_encoder` and `cov_encoder` and pre-contracted once in `prepare_rank2_weights`.
    """
    w = linear1d.weight.squeeze(-1)  # (D,)
    b = linear1d.bias                # (D,)
    u0 = w - w.mean()
    b0 = b - b.mean()
    quad = ((u0 * u0).mean(), (u0 * b0).mean(), (b0 * b0).mean())

    # Attention score coefficients per head: (H,)
    gk = norm_k.weight
    ck = (w_kq @ (gk * u0), w_kq @ (gk * b0), ck3)

    # Value -> output projection coefficients per head: (H, D)
    h = w_kq.shape[0]
    d_head = to_v_w.shape[0] // h
    gv = norm_v.weight
    p1 = (to_v_w @ (gv * u0)).view(h, d_head)
    p2 = (to_v_w @ (gv * b0)).view(h, d_head)
    q1_out = torch.einsum("ohd,hd->ho", w_out_h, p1)
    q2_out = torch.einsum("ohd,hd->ho", w_out_h, p2)
    return quad, ck, (q1_out, q2_out)


def _scalar_scores(
    s: Tensor,
    quad: Triple,
    ck: Triple,
    eps_k: float,
    *,
    mask_nans: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute `(a, r, scores)` for scalar inputs `s` under the rank-2 LayerNorm factorization."""
    if mask_nans:
        is_obs = ~torch.isnan(s)
        s = torch.nan_to_num(s, nan=0.0)
    a_q, b_q, c_q = quad
    r = torch.rsqrt((s * s) * a_q + (2.0 * s) * b_q + (c_q + eps_k))
    a = r * s
    sc = a.unsqueeze(-1) * ck[0] + r.unsqueeze(-1) * ck[1] + ck[2]
    if mask_nans:
        sc = torch.where(is_obs.unsqueeze(-1), sc, float("-inf"))
    return a, r, sc


def prepare_rank2_weights(
    cross_attn: PreNormCross[CrossAttention],
    target_token: Tensor,
    sep_token: Tensor,
    y_encoder: nn.Linear,
    cov_encoder: nn.Linear,
    has_cov: bool,
    has_fut_cov: bool,
    dtype_m: torch.dtype,
) -> tuple[Triple, Triple, Triple | None, Triple | None, Tensor, Tensor, Tensor | None, Tensor]:
    """Pre-contract all small per-head weight matrices in FP32, then cast projection matrices to `dtype_m`."""
    assert cross_attn.norm_k is not None and cross_attn.norm_v is not None
    assert cross_attn.norm_k.eps == cross_attn.norm_v.eps
    attn = cross_attn.fn
    h = attn.heads
    d_head = attn.to_q.out_features // h

    with torch.autocast(device_type=target_token.device.type, enabled=False):
        q1 = attn.to_q(cross_attn.norm(target_token.unsqueeze(0))).view(h, d_head) * (d_head ** -0.5)
        w_k = attn.to_k.weight.view(h, d_head, -1)
        w_kq = torch.einsum("hd,hde->he", q1, w_k)
        w_out_h = attn.to_out.weight.view(-1, h, d_head)

        # Shared LayerNorm-bias terms (identical for y_encoder and cov_encoder):
        ck3 = w_kq @ cross_attn.norm_k.bias
        p3 = (attn.to_v.weight @ cross_attn.norm_v.bias).view(h, d_head)
        q3 = torch.einsum("ohd,hd->ho", w_out_h, p3)

        sep = sep_token.unsqueeze(0)
        k_sep = attn.to_k(cross_attn.norm_k(sep)).view(1, 2, h, d_head)
        v_sep = attn.to_v(cross_attn.norm_v(sep)).view(2, h, d_head)
        s_sep = (k_sep * q1.view(1, 1, h, d_head)).sum(dim=-1)  # (1, 2, H)
        q_sep0 = torch.einsum("ohd,hd->ho", w_out_h, v_sep[0])
        q_sep1 = torch.einsum("ohd,hd->ho", w_out_h, v_sep[1])

        y_quad, y_ck, (qy1, qy2) = _rank2_linear1d_params(
            y_encoder, cross_attn.norm_k, cross_attn.norm_v, w_kq, attn.to_v.weight, w_out_h, ck3
        )
        base_bias = (attn.to_out.bias + target_token.squeeze(0)).to(dtype_m)

        if has_cov:
            z_quad, z_ck, (qz1, qz2) = _rank2_linear1d_params(
                cov_encoder, cross_attn.norm_k, cross_attn.norm_v, w_kq, attn.to_v.weight, w_out_h, ck3
            )
            m_tr = torch.cat([qy1, qy2, qz1, qz2, q3, q_sep0, q_sep1], dim=0).t().contiguous().to(dtype_m)
        else:
            z_quad = z_ck = None
            m_tr = torch.cat([qy1, qy2, q3, q_sep0, q_sep1], dim=0).t().contiguous().to(dtype_m)

        m_sep = None if has_fut_cov else torch.cat([q_sep0, q_sep1], dim=0).t().contiguous().to(dtype_m)

    return y_quad, y_ck, z_quad, z_ck, s_sep, m_tr, m_sep, base_bias


def rank2_embed_core(
    cross_ff: nn.Module,
    R: Tensor,
    y_s: Tensor,
    z_tr_raw: Tensor | None,
    z_te_raw: Tensor | None,
    y_quad: Triple,
    y_ck: Triple,
    z_quad: Triple | None,
    z_ck: Triple | None,
    s_sep: Tensor,
    m_tr: Tensor,
    m_sep: Tensor | None,
    base_bias: Tensor,
    eps_k: float,
) -> Tensor:
    """Compute `R + x_val` using exact rank-2 scalar cross-attention followed by `cross_ff`."""
    bs, train_size = y_s.shape
    target_len = R.shape[1] - train_size
    n_tr = bs * train_size

    # 1. Context timestep coefficients (attending to y_train, optional past covariates, and sep_token):
    a_y, r_y, sc_y = _scalar_scores(y_s.reshape(n_tr), y_quad, y_ck, eps_k)
    sc_y = sc_y.unsqueeze(1)  # (N_tr, 1, H)
    sep_tr = s_sep.expand(n_tr, -1, -1)

    if z_tr_raw is None:
        w = torch.cat([sc_y, sep_tr], dim=1).softmax(dim=1, dtype=torch.float32)
        w0 = w[:, 0]
        coeffs_tr = torch.cat(
            [w0 * a_y.unsqueeze(-1), w0 * r_y.unsqueeze(-1), w0, w[:, 1], w[:, 2]],
            dim=-1,
        )
    else:
        assert z_quad is not None and z_ck is not None
        a_z, r_z, sc_z = _scalar_scores(z_tr_raw, z_quad, z_ck, eps_k, mask_nans=True)
        w = torch.cat([sc_y, sc_z, sep_tr], dim=1).softmax(dim=1, dtype=torch.float32)
        w0 = w[:, 0]
        wz = w[:, 1:-2]
        coeffs_tr = torch.cat(
            [
                w0 * a_y.unsqueeze(-1),
                w0 * r_y.unsqueeze(-1),
                (wz * a_z.unsqueeze(-1)).sum(dim=1),
                (wz * r_z.unsqueeze(-1)).sum(dim=1),
                w0 + wz.sum(dim=1),
                w[:, -2],
                w[:, -1],
            ],
            dim=-1,
        )

    # 2. Target timestep coefficients, linear projection, and residual FFN:
    if z_te_raw is None:
        # No future covariates: every target timestep attends solely to `sep_token`,
        # so a single (1, 1, D) vector broadcasts across all (bs, target_len) targets.
        x_tr = F.linear(coeffs_tr.to(m_tr.dtype), m_tr, base_bias)
        x_tr = (x_tr + cross_ff(x_tr)).view(bs, train_size, -1)

        assert m_sep is not None
        w_sep = s_sep.softmax(dim=1, dtype=torch.float32)
        c_sep = torch.cat([w_sep[:, 0], w_sep[:, 1]], dim=-1).to(m_sep.dtype)
        x_te = F.linear(c_sep, m_sep, base_bias)
        x_te = (x_te + cross_ff(x_te)).unsqueeze(0)
        return torch.cat(
            [R[:, :train_size] + x_tr.to(R.dtype), R[:, train_size:] + x_te.to(R.dtype)],
            dim=1,
        )

    assert z_quad is not None and z_ck is not None
    n_te = bs * target_len
    a_zt, r_zt, sc_zt = _scalar_scores(z_te_raw, z_quad, z_ck, eps_k, mask_nans=True)
    wt = torch.cat([sc_zt, s_sep.expand(n_te, -1, -1)], dim=1).softmax(dim=1, dtype=torch.float32)
    wzt = wt[:, :-2]
    # Pad 2*H leading zeros (for y's qy1, qy2) so target timesteps share the same `m_tr` projection:
    zeros_y = torch.zeros(n_te, 2 * s_sep.shape[-1], device=wt.device, dtype=wt.dtype)
    coeffs_te = torch.cat(
        [
            zeros_y,
            (wzt * a_zt.unsqueeze(-1)).sum(dim=1),
            (wzt * r_zt.unsqueeze(-1)).sum(dim=1),
            wzt.sum(dim=1),
            wt[:, -2],
            wt[:, -1],
        ],
        dim=-1,
    )

    coeffs_all = torch.cat(
        [coeffs_tr.view(bs, train_size, -1), coeffs_te.view(bs, target_len, -1)],
        dim=1,
    ).reshape(bs * R.shape[1], -1)
    x_all = F.linear(coeffs_all.to(m_tr.dtype), m_tr, base_bias)
    x_all = (x_all + cross_ff(x_all)).view(bs, R.shape[1], -1)
    return R + x_all.to(R.dtype)
