from __future__ import annotations

from typing import Callable, cast

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from ..encoder.blocks.attention import CrossAttention, FeedForward
from ..encoder.blocks.utils import PreNorm, PreNormCross
from .layers import Encoder

# ACKNOWLEDGEMENT: code adapted from TabICL implementation:
# https://github.com/soda-inria/tabicl/tree/main


class ICLearningCrossAttn(nn.Module):
    """In-context quantile regressor with cross-attention over target values and covariates.

    1. Embeds context target values and optional covariates into each timestep via cross-attention.
    2. Conditions target timesteps on context timesteps via split self-attention (`Encoder`).
    3. Predicts `nb_quantiles` quantiles for each target timestep.

    Parameters
    ----------
    d_model : int
        Model dimension.
    num_blocks : int
        Number of attention blocks in the ICL encoder.
    nhead : int
        Number of attention heads in the ICL encoder.
    dim_feedforward : int
        Hidden dimension of the feedforward network in the ICL encoder.
    cross_heads : int, default=4
        Number of cross-attention heads used to embed values and covariates.
    cross_dim_head : int, default=64
        Dimension of each cross-attention head.
    dropout : float, default=0.0
        Dropout probability.
    activation : str or callable, default="gelu"
        Activation function used in the feedforward network.
    start_quantile : float, default=0.05
        Lowest predicted quantile level.
    end_quantile : float, default=0.95
        Highest predicted quantile level.
    nb_quantiles : int, default=19
        Number of quantile levels predicted by the output head.
    """

    def __init__(
        self,
        d_model: int,
        num_blocks: int,
        nhead: int,
        dim_feedforward: int,
        cross_heads: int = 4,
        cross_dim_head: int = 64,
        dropout: float = 0.0,
        activation: str | Callable[[Tensor], Tensor] = "gelu",
        start_quantile: float = 0.05,
        end_quantile: float = 0.95,
        nb_quantiles: int = 19,
    ):
        super().__init__()

        self.tf_icl = Encoder(
            num_blocks      = num_blocks,
            d_model         = d_model,
            nhead           = nhead,
            dim_feedforward = dim_feedforward,
            dropout         = dropout,
            activation      = activation,
        )
        self.ln = nn.LayerNorm(d_model)

        # value projector:
        self.y_encoder   = nn.Linear(1, d_model)

        # covar projector:
        self.cov_encoder = nn.Linear(1, d_model)

        # learnable tokens:
        self.target_token = nn.Parameter(torch.randn(1, d_model) * .05)
        self.sep_token    = nn.Parameter(torch.randn(2, d_model) * .05)

        # cross-attn layer:
        self.cross_attn   = nn.ModuleList(
                [
                    PreNormCross(
                        d_model,
                        CrossAttention(
                            query_dim = d_model,
                            key_dim   = d_model,
                            value_dim = d_model,
                            heads     = cross_heads,
                            dim_head  = cross_dim_head,
                        ),
                        k_dim = d_model,
                        v_dim = d_model,
                    ),
                    PreNorm(d_model, FeedForward(d_model)),
                ]
            )
        # quantile head:
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, nb_quantiles)
        )

        self.start_quantile  = start_quantile
        self.end_quantile    = end_quantile
        self.nb_quantiles    = nb_quantiles
        self.d_model         = d_model

        # check bf16 compatibility
        self._bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self._rank2_embed_fn = self._rank2_embed_core

    @staticmethod
    def _rank2_linear1d_params(
        linear1d: nn.Linear,
        norm_k: nn.LayerNorm,
        norm_v: nn.LayerNorm,
        w_kq: Tensor,
        to_v_w: Tensor,
        to_out_w: Tensor,
    ) -> tuple[tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]:
        """Pre-contract a scalar `nn.Linear(1, D)` through `norm_k -> q1·to_k` and `norm_v -> to_v -> to_out`.

        For any scalar `s`, `LayerNorm(s * w + b) = (r(s) * s) * (g * u0) + r(s) * (g * b0) + beta`,
        where `r(s) = rsqrt(A * s^2 + 2 * B * s + C + eps)`. Contracting the downstream linear maps
        into 3 constant vectors per head avoids materializing any `(N, D)` or `(N, K, D)` tensors.
        """
        w = linear1d.weight.squeeze(-1)  # (D,)
        b = linear1d.bias                # (D,)
        u0 = w - w.mean()
        b0 = b - b.mean()
        quad_a = (u0 * u0).mean()
        quad_b = (u0 * b0).mean()
        quad_c = (b0 * b0).mean()

        # Attention score coefficients per head: (H,)
        gk, bk = norm_k.weight, norm_k.bias
        ck1 = w_kq @ (gk * u0)
        ck2 = w_kq @ (gk * b0)
        ck3 = w_kq @ bk

        # Value -> output projection coefficients per head: (H, D)
        h = w_kq.shape[0]
        d_head = to_v_w.shape[0] // h
        gv, bv = norm_v.weight, norm_v.bias
        p1 = (to_v_w @ (gv * u0)).view(h, d_head)
        p2 = (to_v_w @ (gv * b0)).view(h, d_head)
        p3 = (to_v_w @ bv).view(h, d_head)
        w_out_h = to_out_w.view(-1, h, d_head)
        q1_out = torch.einsum("ohd,hd->ho", w_out_h, p1)
        q2_out = torch.einsum("ohd,hd->ho", w_out_h, p2)
        q3_out = torch.einsum("ohd,hd->ho", w_out_h, p3)
        return (quad_a, quad_b, quad_c), (ck1, ck2, ck3), (q1_out, q2_out, q3_out)

    def _rank2_embed_core(
        self,
        R: Tensor,
        y_s: Tensor,
        z_tr_raw: Tensor | None,
        z_te_raw: Tensor | None,
        y_quad: tuple[Tensor, Tensor, Tensor],
        y_ck: tuple[Tensor, Tensor, Tensor],
        z_quad: tuple[Tensor, Tensor, Tensor] | None,
        z_ck: tuple[Tensor, Tensor, Tensor] | None,
        s_sep: Tensor,
        m_tr: Tensor,
        m_sep: Tensor | None,
        base_bias: Tensor,
        eps_k: float,
    ) -> Tensor:
        """Compute `R + x_val` using exact rank-2 scalar cross-attention followed by `cross_ff`."""
        cross_ff = self.cross_attn[1]
        bs, train_size = y_s.shape
        target_len = R.shape[1] - train_size
        n_tr = bs * train_size

        s_y = y_s.reshape(n_tr)
        ay, by, cy = y_quad
        r_y = torch.rsqrt((s_y * s_y) * ay + (2.0 * s_y) * by + (cy + eps_k))
        a_y = r_y * s_y
        sc_y = (a_y.unsqueeze(-1) * y_ck[0] + r_y.unsqueeze(-1) * y_ck[1] + y_ck[2]).unsqueeze(1)

        if z_tr_raw is None:
            scores = torch.cat([sc_y, s_sep.expand(n_tr, -1, -1)], dim=1)  # (N_tr, 3, H)
            w = scores.softmax(dim=1, dtype=torch.float32)
            w0 = w[:, 0]
            coeffs = torch.cat(
                [w0 * a_y.unsqueeze(-1), w0 * r_y.unsqueeze(-1), w0, w[:, 1], w[:, 2]],
                dim=-1,
            ).to(m_tr.dtype)
            x_tr = F.linear(coeffs, m_tr, base_bias)
            x_tr = (x_tr + cross_ff(x_tr)).view(bs, train_size, -1)

            assert m_sep is not None
            w_sep = s_sep.softmax(dim=1, dtype=torch.float32)
            c_sep = torch.cat([w_sep[:, 0], w_sep[:, 1]], dim=-1).to(m_sep.dtype)
            x_te = F.linear(c_sep, m_sep, base_bias)
            x_te = (x_te + cross_ff(x_te)).unsqueeze(0)  # (1, 1, D) broadcasts over (bs, target_len)
            return torch.cat(
                [R[:, :train_size] + x_tr.to(R.dtype), R[:, train_size:] + x_te.to(R.dtype)],
                dim=1,
            )

        assert z_quad is not None and z_ck is not None
        az, bz, cz = z_quad
        is_obs_tr = ~torch.isnan(z_tr_raw)
        z_tr = torch.nan_to_num(z_tr_raw, nan=0.0)
        r_z = torch.rsqrt((z_tr * z_tr) * az + (2.0 * z_tr) * bz + (cz + eps_k))
        a_z = r_z * z_tr
        sc_z = a_z.unsqueeze(-1) * z_ck[0] + r_z.unsqueeze(-1) * z_ck[1] + z_ck[2]
        sc_z = torch.where(is_obs_tr.unsqueeze(-1), sc_z, float("-inf"))

        scores = torch.cat([sc_y, sc_z, s_sep.expand(n_tr, -1, -1)], dim=1)
        w = scores.softmax(dim=1, dtype=torch.float32)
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

        if z_te_raw is None:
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

        n_te = bs * target_len
        is_obs_te = ~torch.isnan(z_te_raw)
        z_te = torch.nan_to_num(z_te_raw, nan=0.0)
        r_zt = torch.rsqrt((z_te * z_te) * az + (2.0 * z_te) * bz + (cz + eps_k))
        a_zt = r_zt * z_te
        sc_zt = a_zt.unsqueeze(-1) * z_ck[0] + r_zt.unsqueeze(-1) * z_ck[1] + z_ck[2]
        sc_zt = torch.where(is_obs_te.unsqueeze(-1), sc_zt, float("-inf"))

        scores_t = torch.cat([sc_zt, s_sep.expand(n_te, -1, -1)], dim=1)
        wt = scores_t.softmax(dim=1, dtype=torch.float32)
        wzt = wt[:, :-2]
        # Pad 2*H leading zeros (qy1, qy2) so target timesteps reuse the exact same m_tr projection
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

    def _cross_attend_tokens(
        self,
        q1: Tensor,
        s_sep: Tensor,
        v_sep: Tensor,
        dyn_tokens: Tensor | None,
        dyn_mask: Tensor | None,
        bs: int,
        seq_len: int,
    ) -> Tensor:
        """Apply value/covariate cross-attention + FFN reusing pre-projected `target_token`/`sep_token`.

        Used as fallback when `CrossAttention` dropout is active during training.
        """
        cross_attn, cross_ff = self.cross_attn
        attn = cross_attn.fn
        h = attn.heads
        d_head = attn.to_q.out_features // h
        dropout_p = attn.dropout if self.training else 0.0

        if dyn_tokens is None and dropout_p == 0.0:
            w_sep = s_sep.softmax(dim=1, dtype=torch.float32).to(v_sep.dtype).unsqueeze(-1)
            out = (w_sep * v_sep).sum(dim=1).reshape(1, 1, -1)
            x = attn.resid_drop(attn.to_out(out)) + self.target_token.unsqueeze(0)
            x = cross_ff(x) + x
            return x.expand(bs, seq_len, -1)

        n_tokens = bs * seq_len
        if dyn_tokens is None:
            w = s_sep.expand(n_tokens, -1, -1).softmax(dim=1, dtype=torch.float32).to(v_sep.dtype)
            w = F.dropout(w, p=dropout_p, training=self.training).unsqueeze(-1)
            out = (w * v_sep).sum(dim=1).reshape(n_tokens, 1, -1)
        else:
            k_len = dyn_tokens.shape[1]
            k_dyn = attn.to_k(cross_attn.norm_k(dyn_tokens)).view(n_tokens, k_len, h, d_head)
            v_dyn = attn.to_v(cross_attn.norm_v(dyn_tokens)).view(n_tokens, k_len, h, d_head)
            s_dyn = (k_dyn * q1).sum(dim=-1)  # (N, K, H)
            if dyn_mask is not None:
                s_dyn = s_dyn.masked_fill(~dyn_mask.unsqueeze(-1), float("-inf"))
            scores = torch.cat([s_dyn, s_sep.expand(n_tokens, -1, -1)], dim=1)  # (N, K + 2, H)
            w = scores.softmax(dim=1, dtype=torch.float32).to(v_dyn.dtype)
            if dropout_p > 0.0:
                w = F.dropout(w, p=dropout_p, training=self.training)
            w = w.unsqueeze(-1)
            out = (w[:, :k_len] * v_dyn).sum(dim=1) + (w[:, k_len:] * v_sep).sum(dim=1)
            out = out.reshape(n_tokens, 1, -1)

        x = attn.resid_drop(attn.to_out(out)) + self.target_token.unsqueeze(0)
        x = cross_ff(x) + x
        return x.view(bs, seq_len, -1)

    def _icl_predictions(
        self,
        R: Tensor,
        y_train: Tensor,
        y_cov: Tensor | None = None,
        target_only: bool = True,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute quantile predictions for target timesteps (or all timesteps if `target_only=False`).

        Parameters
        ----------
        R : Tensor of shape (B, T, D)
            Per-timestep representations from the encoder, with context first (`[:train_size]`)
            and target timesteps after (`[train_size:]`).
        y_train : Tensor of shape (B, train_size, 1)
            Observed context values.
        y_cov : Tensor of shape (B, C, T_cov, 1), optional
            Optional covariates (`T_cov == train_size` or `T_cov == T`), may contain NaNs.
        target_only : bool, default=True
            If True, skip computing context outputs in the final Transformer block, LayerNorm,
            and quantile decoder, returning shape `(B, T - train_size, nb_quantiles)`.
        context_mask : Tensor of shape (B, train_size), optional
            Boolean mask where `True` marks observed context tokens and `False` masks out
            missing/padded context tokens in `tf_icl` attention.

        Returns
        -------
        Tensor of shape (B, T - train_size, nb_quantiles) or (B, T, nb_quantiles)
            Predicted quantiles.
        """
        train_size = y_train.shape[1]
        target_len = R.shape[1] - train_size
        bs = len(y_train)
        if context_mask is not None:
            context_mask = context_mask.bool().reshape(bs, train_size)
            y_train = torch.where(context_mask.unsqueeze(-1), y_train, torch.zeros_like(y_train))
        is_cuda = R.device.type == "cuda"
        use_bf16 = is_cuda and self._bf16_supported
        out_dtype = y_train.dtype

        cross_attn = cast(PreNormCross[CrossAttention], self.cross_attn[0])
        assert cross_attn.norm_k is not None and cross_attn.norm_v is not None
        attn = cross_attn.fn
        h = attn.heads
        d_head = attn.to_q.out_features // h
        use_rank2 = (
            (not self.training or attn.dropout == 0.0)
            and cross_attn.norm_k.eps == cross_attn.norm_v.eps
        )

        # The mean quantile loss can produce gradients below the FP16 range during training;
        # keep the contractions in input precision when training, and use FP16 in eval on CUDA.
        use_fp16 = is_cuda and not self.training
        with torch.autocast(device_type=R.device.type, dtype=torch.float16, enabled=use_fp16):
            if use_rank2:
                has_cov = y_cov is not None and y_cov.shape[1] > 0
                has_fut_cov = has_cov and y_cov.shape[-2] > train_size
                dtype_m = torch.float16 if use_fp16 else out_dtype

                # Pre-contract tiny weight matrices in FP32, then cast to autocast dtype
                with torch.autocast(device_type=R.device.type, enabled=False):
                    q1 = attn.to_q(cross_attn.norm(self.target_token.unsqueeze(0))).view(h, d_head) * (d_head ** -0.5)
                    w_k = attn.to_k.weight.view(h, d_head, -1)
                    w_kq = torch.einsum("hd,hde->he", q1, w_k)

                    sep = self.sep_token.unsqueeze(0)
                    k_sep = attn.to_k(cross_attn.norm_k(sep)).view(1, 2, h, d_head)
                    v_sep = attn.to_v(cross_attn.norm_v(sep)).view(2, h, d_head)
                    s_sep = (k_sep * q1.view(1, 1, h, d_head)).sum(dim=-1)  # (1, 2, H)

                    w_out_h = attn.to_out.weight.view(-1, h, d_head)
                    q_sep0 = torch.einsum("ohd,hd->ho", w_out_h, v_sep[0])
                    q_sep1 = torch.einsum("ohd,hd->ho", w_out_h, v_sep[1])

                    y_quad, y_ck, (qy1, qy2, qy3) = self._rank2_linear1d_params(
                        self.y_encoder, cross_attn.norm_k, cross_attn.norm_v, w_kq, attn.to_v.weight, attn.to_out.weight
                    )
                    base_bias = (attn.to_out.bias + self.target_token.squeeze(0)).to(dtype_m)

                    if has_cov:
                        z_quad, z_ck, (qz1, qz2, _qz3) = self._rank2_linear1d_params(
                            self.cov_encoder, cross_attn.norm_k, cross_attn.norm_v, w_kq, attn.to_v.weight, attn.to_out.weight
                        )
                        m_tr = torch.cat([qy1, qy2, qz1, qz2, qy3, q_sep0, q_sep1], dim=0).t().contiguous().to(dtype_m)
                    else:
                        z_quad = z_ck = None
                        m_tr = torch.cat([qy1, qy2, qy3, q_sep0, q_sep1], dim=0).t().contiguous().to(dtype_m)

                    m_sep = None if has_fut_cov else torch.cat([q_sep0, q_sep1], dim=0).t().contiguous().to(dtype_m)

                y_s = y_train.squeeze(-1).float()
                z_tr_raw = z_te_raw = None
                if has_cov:
                    assert y_cov is not None and y_cov.shape[-2] >= train_size
                    z_raw = y_cov[..., 0].float()
                    z_tr_raw = z_raw[:, :, :train_size].permute(0, 2, 1).reshape(bs * train_size, -1)
                    if has_fut_cov:
                        z_te_raw = z_raw[:, :, train_size:].permute(0, 2, 1).reshape(bs * target_len, -1)

                R_in = self._rank2_embed_fn(
                    R,
                    y_s,
                    z_tr_raw,
                    z_te_raw,
                    y_quad,
                    y_ck,
                    z_quad,
                    z_ck,
                    s_sep,
                    m_tr,
                    m_sep,
                    base_bias,
                    cross_attn.norm_k.eps,
                )
            else:
                # Fallback path when CrossAttention dropout is active during training
                q1 = attn.to_q(cross_attn.norm(self.target_token.unsqueeze(0))).view(1, 1, h, d_head) * (d_head ** -0.5)
                sep = self.sep_token.unsqueeze(0)
                k_sep = attn.to_k(cross_attn.norm_k(sep)).view(1, 2, h, d_head)
                v_sep = attn.to_v(cross_attn.norm_v(sep)).view(1, 2, h, d_head)
                s_sep = (k_sep * q1).sum(dim=-1)  # (1, 2, H)

                y = self.y_encoder(y_train.float())
                train_dyn: list[Tensor] = [y.reshape(bs * train_size, 1, -1)]
                train_mask: Tensor | None = None
                test_dyn: Tensor | None = None
                test_mask: Tensor | None = None

                if y_cov is not None:
                    assert y_cov.shape[-2] >= train_size
                    is_observed = ~torch.isnan(y_cov)  # (bs, C, T_cov, 1)
                    z = self.cov_encoder(torch.nan_to_num(y_cov, nan=0.0))  # (bs, C, T_cov, d)

                    train_dyn.append(
                        rearrange(z[:, :, :train_size, :], "b c t d -> (b t) c d", b=bs, t=train_size)
                    )
                    train_mask = torch.cat(
                        [
                            torch.ones(bs * train_size, 1, device=z.device, dtype=torch.bool),
                            rearrange(is_observed[..., :train_size, 0], "b c t -> (b t) c"),
                        ],
                        dim=1,
                    )

                    if z.shape[-2] > train_size:
                        test_dyn = rearrange(z[:, :, train_size:, :], "b c t d -> (b t) c d", b=bs, t=target_len)
                        test_mask = rearrange(is_observed[..., train_size:, 0], "b c t -> (b t) c")

                train_dyn_cat = train_dyn[0] if len(train_dyn) == 1 else torch.cat(train_dyn, dim=1)
                x_tr = self._cross_attend_tokens(q1, s_sep, v_sep, train_dyn_cat, train_mask, bs, train_size)
                x_te = self._cross_attend_tokens(q1, s_sep, v_sep, test_dyn, test_mask, bs, target_len)
                R_in = R + torch.cat([x_tr, x_te], dim=1).to(R.dtype)

        with torch.autocast(device_type=R.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            src = self.tf_icl(R_in, train_size=train_size, target_only=target_only, context_mask=context_mask)

        # Keep final LayerNorm and quantile decoder in FP32
        src = self.ln(src.to(out_dtype))
        return self.decoder(src)

    def forward(
        self,
        R: Tensor,
        y_train: Tensor,
        y_cov: Tensor | None = None,
        context_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict target quantiles conditioned on context observations and optional covariates.

        Parameters
        ----------
        R : Tensor of shape (B, T, D)
            Per-timestep representations from the encoder (`T = train_size + target_len`).
        y_train : Tensor of shape (B, train_size, 1)
            Observed context values.
        y_cov : Tensor of shape (B, C, T_cov, 1), optional
            Optional covariates (`T_cov == train_size` or `T_cov == T`), may contain NaNs.
        context_mask : Tensor of shape (B, train_size), optional
            Boolean mask where `True` marks observed context tokens and `False` masks out
            missing/padded context tokens.

        Returns
        -------
        Tensor of shape (B, T - train_size, nb_quantiles)
            Predicted quantiles at target timesteps.
        """
        train_size = y_train.shape[1]
        if y_cov is not None:
            assert (y_cov.shape[2] == train_size) or (y_cov.shape[2] == R.shape[1])
        return self._icl_predictions(R, y_train, y_cov, target_only=True, context_mask=context_mask)
