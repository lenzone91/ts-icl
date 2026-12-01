from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from .nerf import (
    MultiScaleNeRFEncoding,
    NeRFEncoding,
)
from .blocks import (
    Attention,
    CrossAttention,
    FeedForward,
    MultiScaleAttention,
    PreNorm,
    PreNormCross,
)
from .blocks.attention import _sdpa

# ACKNOWLEDGEMENT: code adapted from Aroma implementation https://github.com/LouisSerrano/aroma,
# itself adapted from perceiver implementation by lucidrains

class PerceiverEncoder(nn.Module):
    """Perceiver-based time-series encoder with channel mixing and multi-scale decoding.

    Compresses observed `(series, coords)` and optional covariates `(series_covar, coords_covar)`
    into `num_latents` latent tokens via geometry + value cross-attention, processes latents with
    weight-shared self-attention and channel cross-attention, and decodes localized features at
    `target_coords` using multi-scale Fourier queries.

    Adapted from AROMA (https://github.com/LouisSerrano/aroma) and lucidrains' Perceiver.

    Parameters
    ----------
    num_latents : int, default=64
        Number of learnable latent tokens (`M`).
    hidden_dim : int, default=64
        Hidden dimension of latent tokens during encoding and processing.
    latent_dim : int, default=16
        Bottleneck dimension (`mean_fc` -> `lift_z`) before latent self-attention.
    depth : int, default=3
        Number of weight-shared passes for pre-mix self-attention, channel cross-attention,
        and post-mix self-attention.
    latent_heads : int, default=8
        Number of attention heads in latent self-attention.
    latent_dim_head : int, default=64
        Per-head dimension in latent self-attention.
    cross_heads : int, default=8
        Number of attention heads in geometry, value, channel, and decoder cross-attention.
    cross_dim_head : int, default=64
        Per-head dimension in cross-attention blocks.
    max_pos_encoding_freq : int, default=4
        Maximum log2 frequency for the encoder NeRF positional encoding.
    num_freq : int, default=12
        Number of frequencies per scale for encoder and decoder Fourier embeddings.
    scales : Sequence[int], default=[3, 4, 5]
        Log2 frequency bounds for each band of the multi-scale decoder queries.
    mlp_feature_dim : int, default=16
        Output feature dimension per scale from `decoder_cross_attn` (`out_dim = len(scales) * mlp_feature_dim`).
    """

    def __init__(
        self,
        num_latents: int = 64,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        depth: int = 3,
        latent_heads: int = 8,
        latent_dim_head: int = 64,
        cross_heads: int = 8,
        cross_dim_head: int = 64,
        max_pos_encoding_freq: int = 4,
        num_freq: int = 12,
        scales: Sequence[int] = [3, 4, 5],
        mlp_feature_dim: int = 16,
    ):
        super().__init__()

        self.depth = depth
        self.num_latents = num_latents

        self.pos_encoding = NeRFEncoding(
            num_freq=num_freq,
            max_freq_log2=max_pos_encoding_freq,
        )
        key_dim = self.pos_encoding.out_dim

        # initialize latent tokens (truncated normal with small std so initial noise doesn't dominate residual):
        self.latents = nn.Parameter(torch.empty(num_latents, hidden_dim))
        nn.init.trunc_normal_(self.latents, std=0.02)

        # a. project scalar values to hidden_dim:
        self.lift_values = nn.Linear(1, hidden_dim)

        # b. cross attend the coordinates:
        self.cross_attend_geo = nn.ModuleList(
            [
                PreNormCross(
                    hidden_dim,
                    CrossAttention(
                        query_dim = hidden_dim,
                        key_dim   = key_dim,
                        value_dim = key_dim,
                        heads     = cross_heads,
                        dim_head  = cross_dim_head,
                    ),
                    k_dim = key_dim,
                    v_dim = key_dim,
                ),
                PreNorm(hidden_dim, FeedForward(hidden_dim)),
            ]
        )

        # c. cross-attend the values:
        self.cross_attend_blocks = nn.ModuleList(
            [
                PreNormCross(
                    hidden_dim,
                    CrossAttention(
                        query_dim = hidden_dim,
                        key_dim   = key_dim,
                        value_dim = hidden_dim,
                        heads     = cross_heads,
                        dim_head  = cross_dim_head,
                    ),
                    k_dim = key_dim,
                    v_dim = hidden_dim,
                ),
                PreNorm(hidden_dim, FeedForward(hidden_dim)),
            ]
        )

        # d. self-attention in latent space (one shared SA + FFN block reused across `depth` passes before & after mixing):
        shared_latent_block = nn.ModuleList([
            PreNorm(hidden_dim, Attention(query_dim=hidden_dim, heads=latent_heads, dim_head=latent_dim_head)),
            PreNorm(hidden_dim, FeedForward(hidden_dim)),
        ])
        self.layers_before_mixing = nn.ModuleList([shared_latent_block for _ in range(depth)])
        self.layers_after_mixing  = nn.ModuleList([shared_latent_block for _ in range(depth)])

        # e. cross-attend channels (one shared Cross-Attention + FFN block reused across `depth` passes):
        shared_channel_block = nn.ModuleList([
            PreNorm(hidden_dim, CrossAttention(query_dim=hidden_dim, key_dim=hidden_dim,
                                               value_dim=hidden_dim, heads=cross_heads,
                                               dim_head=cross_dim_head)),
            PreNorm(hidden_dim, FeedForward(hidden_dim)),
        ])
        self.cross_attend_channels = nn.ModuleList([shared_channel_block for _ in range(depth)])

        # f. multi-scale cross-attention decoder:
        self.pos_query = MultiScaleNeRFEncoding(
            num_freqs_per_scale=num_freq,
            scales=scales,
        )
        queries_dim = self.pos_query.out_dim_per_scale

        self.decoder_cross_attn = PreNorm(
            queries_dim,
            MultiScaleAttention(
                query_dim   = queries_dim,
                context_dim = hidden_dim,
                out_dim     = mlp_feature_dim,
                heads       = cross_heads,
                dim_head    = cross_dim_head,
            ),
            context_dim = hidden_dim,
        )

        self.mean_fc   = nn.Linear(hidden_dim, latent_dim)
        self.lift_z    = nn.Linear(latent_dim, hidden_dim)
        self.out_dim   = len(scales) * mlp_feature_dim
        self._bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self._process_latents_fn = self._process_latents

    def _val_rank2_params(
        self,
        d: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pre-contract `lift_values -> norm_v -> to_v -> to_out` into rank-2 + constant head factors.

        For scalar inputs `s`, `to_out(to_v(norm_v(lift_values(s))))` equals
        `(r(s)*s) * q1_out + r(s) * q2_out + q3_out` per head, avoiding `(B*C, T, D)` value tensors.
        """
        cross_attn = self.cross_attend_blocks[0]
        attn = cross_attn.fn
        h = attn.heads
        d_head = attn.to_q.out_features // h

        with torch.autocast(device_type=self.lift_values.weight.device.type, enabled=False):
            w = self.lift_values.weight.squeeze(-1)
            bias = self.lift_values.bias
            u0 = w - w.mean()
            b0 = bias - bias.mean()
            quad_a = (u0 * u0).mean()
            quad_b = (u0 * b0).mean()
            quad_c = (b0 * b0).mean()
            gv, bv = cross_attn.norm_v.weight, cross_attn.norm_v.bias
            p1 = (attn.to_v.weight @ (gv * u0)).view(h, d_head)
            p2 = (attn.to_v.weight @ (gv * b0)).view(h, d_head)
            p3 = (attn.to_v.weight @ bv).view(h, d_head)
            w_out_h = attn.to_out.weight.view(d, h, d_head)
            q1_out = torch.einsum("ohd,hd->ho", w_out_h, p1)
            q2_out = torch.einsum("ohd,hd->ho", w_out_h, p2)
            q3_out = torch.einsum("ohd,hd->o", w_out_h, p3) + attn.to_out.bias
            eps_v = cross_attn.norm_v.eps

        return quad_a, quad_b, quad_c, eps_v, q1_out, q2_out, q3_out

    def _val_xattn_rank2_shared(
        self,
        x_unique: torch.Tensor,
        k_unique: torch.Tensor,
        series_all: torch.Tensor,
        mask_unique: torch.Tensor | None,
        b: int,
        c: int,
    ) -> torch.Tensor:
        """Exact rank-2 + shared-QK value cross-attention when all batch/channel grids match."""
        cross_attn = self.cross_attend_blocks[0]
        attn = cross_attn.fn
        h = attn.heads
        d_head = attn.to_q.out_features // h
        u, m, d = x_unique.shape
        t = k_unique.shape[1]

        quad_a, quad_b, quad_c, eps_v, q1_out, q2_out, q3_out = self._val_rank2_params(d)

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
            ab_t = ab.permute(1, 0, 2).reshape(t, 2 * b)
            c12 = (attn_w[0].reshape(h * m, t) @ ab_t).view(h, m, b, 2)
            out = c12[..., 0].permute(2, 1, 0) @ q1_d + c12[..., 1].permute(2, 1, 0) @ q2_d + q3_d
            if mask_unique is not None:
                out = out * mask_unique[0].any()
            return out + x_unique.expand(b, -1, -1)

        ab_3d = ab.view(b, c, t, 2)
        ab_tgt = ab_3d[:, 0].permute(1, 0, 2).reshape(t, 2 * b)
        c12_tgt = (attn_w[0].reshape(h * m, t) @ ab_tgt).view(h, m, b, 2)
        out_tgt = c12_tgt[..., 0].permute(2, 1, 0) @ q1_d + c12_tgt[..., 1].permute(2, 1, 0) @ q2_d + q3_d

        n_cov = b * (c - 1)
        ab_cov = ab_3d[:, 1:].reshape(n_cov, t, 2).permute(1, 0, 2).reshape(t, 2 * n_cov)
        c12_cov = (attn_w[1].reshape(h * m, t) @ ab_cov).view(h, m, n_cov, 2)
        out_cov = c12_cov[..., 0].permute(2, 1, 0) @ q1_d + c12_cov[..., 1].permute(2, 1, 0) @ q2_d + q3_d

        if mask_unique is not None:
            out_tgt = out_tgt * mask_unique[0].any()
            out_cov = out_cov * mask_unique[1].any()

        out_tgt = (out_tgt + x_unique[0]).unsqueeze(1)
        out_cov = out_cov.view(b, c - 1, m, d) + x_unique[1]
        return torch.cat([out_tgt, out_cov], dim=1).reshape(b * c, m, d)

    def _val_xattn_rank2_irregular(
        self,
        x: torch.Tensor,
        k: torch.Tensor,
        series_all: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Exact rank-2 value cross-attention for irregular grids or per-sample masks (e.g. imputation, NaN covars).

        Aggregates only the 2 scalar basis channels `[r(s)*s, r(s)]` through SDPA (avoiding
        `lift_values`, `norm_v`, `to_v`, and dense `(B*C, T, 512)` value tensors), then applies
        the pre-contracted `to_out` projection.
        """
        cross_attn = self.cross_attend_blocks[0]
        attn = cross_attn.fn
        h = attn.heads
        d_head = attn.to_q.out_features // h
        d = x.shape[-1]

        quad_a, quad_b, quad_c, eps_v, q1_out, q2_out, q3_out = self._val_rank2_params(d)

        s = series_all.squeeze(-1).float()
        r = torch.rsqrt((s * s) * quad_a + (2.0 * s) * quad_b + (quad_c + eps_v))
        ab = torch.stack([r * s, r], dim=-1)  # (N, T, 2)

        q = attn.to_q(cross_attn.norm(x)).unflatten(-1, (h, d_head)).transpose(1, 2)
        k_proj = attn.to_k(cross_attn.norm_k(k)).unflatten(-1, (h, d_head)).transpose(1, 2)

        # Keep D_v == D_k for unmasked FP16/BF16 training so SDPA uses FlashAttention-2 backward;
        # otherwise pad to width 8 for minimal memory with mem-efficient SDPA.
        v_width = d_head if (mask is None and self.training and q.dtype in (torch.float16, torch.bfloat16)) else min(d_head, 8)
        v_pad = F.pad(ab.to(q.dtype), (0, v_width - 2))[:, None].expand(-1, h, -1, -1)

        pooled = _sdpa(q, k_proj, v_pad, mask=mask, dropout_p=0.0)[..., :2].transpose(1, 2)  # (N, M, H, 2)
        q1_d, q2_d, q3_d = q1_out.to(pooled.dtype), q2_out.to(pooled.dtype), q3_out.to(pooled.dtype)
        out = pooled[..., 0] @ q1_d + pooled[..., 1] @ q2_d + q3_d
        if mask is not None:
            valid_rows = mask.bool().reshape(mask.shape[0], -1).any(dim=-1)
            out = out * valid_rows.view(-1, 1, 1)
        return out + x

    def _process_latents(self, x: torch.Tensor, b: int, c: int) -> torch.Tensor:
        """Process latent tokens: bottleneck, pre-mix SA, channel cross-attention, post-mix SA."""
        x = self.lift_z(self.mean_fc(x))
        m = self.num_latents

        if self.depth > 0:
            sa_pn, sa_ff = self.layers_before_mixing[0]
            sa = sa_pn.fn
            h_sa = sa.heads
            dh_sa = sa.to_q.out_features // h_sa
            sa_drop = sa.dropout if self.training else 0.0
            w_qkv = torch.cat([sa.to_q.weight, sa.to_kv.weight], dim=0)

            for _ in range(self.depth):
                q, k, v = F.linear(sa_pn.norm(x), w_qkv).chunk(3, dim=-1)
                q = q.view(x.shape[0], m, h_sa, dh_sa).transpose(1, 2)
                k = k.view(x.shape[0], m, h_sa, dh_sa).transpose(1, 2)
                v = v.view(x.shape[0], m, h_sa, dh_sa).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=sa_drop)
                out = out.transpose(1, 2).reshape(x.shape[0], m, -1)
                x = x + sa.resid_drop(sa.to_out(out))
                x = x + sa_ff(x)

        x = x.view(b, c, m, -1).transpose(1, 2).reshape(b * m, c, -1)
        x_auto_reg = x[:, :1, :]

        if self.depth > 0:
            ca_pn, ca_ff = self.cross_attend_channels[0]
            ca = ca_pn.fn
            ca_drop = ca.dropout if self.training else 0.0
            if c == 1 and self.training:
                # Keep query/key parameters in the training graph for the optimizer.
                for _ in range(self.depth):
                    x_auto_reg = x_auto_reg + ca_pn(x_auto_reg, k=x, v=x)
                    x_auto_reg = x_auto_reg + ca_ff(x_auto_reg)
            elif c == 1 and ca_drop == 0.0:
                attn_out = ca.resid_drop(ca.to_out(ca.to_v(x)))
                for _ in range(self.depth):
                    x_auto_reg = x_auto_reg + attn_out
                    x_auto_reg = x_auto_reg + ca_ff(x_auto_reg)
            else:
                h_ca = ca.heads
                dh_ca = ca.to_q.out_features // h_ca
                w_kv = torch.cat([ca.to_k.weight, ca.to_v.weight], dim=0)
                k_c, v_c = F.linear(x, w_kv).chunk(2, dim=-1)
                k_c = k_c.view(x.shape[0], c, h_ca, dh_ca)
                v_c = v_c.view(x.shape[0], c, h_ca, dh_ca)
                scale = dh_ca ** -0.5
                for _ in range(self.depth):
                    q_c = ca.to_q(ca_pn.norm(x_auto_reg)).view(x.shape[0], 1, h_ca, dh_ca) * scale
                    w = (q_c * k_c).sum(dim=-1).softmax(dim=1, dtype=torch.float32).to(v_c.dtype)
                    if ca_drop > 0.0:
                        w = F.dropout(w, p=ca_drop, training=self.training)
                    out = (w.unsqueeze(-1) * v_c).sum(dim=1).reshape(x.shape[0], 1, -1)
                    x_auto_reg = x_auto_reg + ca.resid_drop(ca.to_out(out))
                    x_auto_reg = x_auto_reg + ca_ff(x_auto_reg)

        x = x_auto_reg.view(b, m, -1)

        if self.depth > 0:
            for _ in range(self.depth):
                q, k, v = F.linear(sa_pn.norm(x), w_qkv).chunk(3, dim=-1)
                q = q.view(b, m, h_sa, dh_sa).transpose(1, 2)
                k = k.view(b, m, h_sa, dh_sa).transpose(1, 2)
                v = v.view(b, m, h_sa, dh_sa).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=sa_drop)
                out = out.transpose(1, 2).reshape(b, m, -1)
                x = x + sa.resid_drop(sa.to_out(out))
                x = x + sa_ff(x)

        return x

    @property
    def can_fuse_out_proj(self) -> bool:
        """True when `decoder_cross_attn` is deterministic so `to_out` can fuse with `out_proj`."""
        return not (self.training and self.decoder_cross_attn.fn.dropout > 0.0)

    def _decode_fused_proj(
        self,
        queries: torch.Tensor,
        x: torch.Tensor,
        out_proj: nn.Linear,
    ) -> torch.Tensor:
        """Run `decoder_cross_attn` with its `to_out` weights contracted into `out_proj` (`to_tf_icl`)."""
        pn = self.decoder_cross_attn
        attn = pn.fn
        b, t, s, _ = queries.shape
        h = attn.heads
        d_head = attn.to_q.out_features // h
        inner_dim = h * d_head
        m = x.shape[1]

        if queries.shape[0] > 1 and queries.stride(0) == 0:
            q_u = attn.to_q(pn.norm(queries[:1])).view(1, t, s, h, d_head).permute(0, 3, 2, 1, 4).reshape(1, h, s * t, d_head)
            q = q_u.expand(b, -1, -1, -1)
        else:
            q = attn.to_q(pn.norm(queries)).view(b, t, s, h, d_head).permute(0, 3, 2, 1, 4).reshape(b, h, s * t, d_head)

        k, v = attn.to_kv(pn.norm_context(x)).chunk(2, dim=-1)
        k = k.view(b, m, h, d_head).transpose(1, 2)
        v = v.view(b, m, h, d_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn.dropout if self.training else 0.0)
        out = out.view(b, h, s, t, d_head).permute(0, 3, 2, 1, 4).reshape(b, t, s * inner_dim)

        w_tf = out_proj.weight.view(out_proj.out_features, s, attn.to_out.out_features)
        w_merged = torch.einsum("osd,di->osi", w_tf, attn.to_out.weight).reshape(out_proj.out_features, s * inner_dim)
        b_merged = out_proj.bias
        if attn.to_out.bias is not None:
            b_from_out = F.linear(attn.to_out.bias.repeat(s), out_proj.weight)
            b_merged = b_from_out if b_merged is None else b_merged + b_from_out
        return F.linear(out, w_merged.to(out.dtype), None if b_merged is None else b_merged.to(out.dtype))

    def _pad(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        series_covar: torch.Tensor,
        coords_covar: torch.Tensor,
        mask: torch.Tensor | None,
        covariate_observed: torch.Tensor | None,
        covariates_complete: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Align target and covariate sequence lengths by zero-padding the shorter side and merging masks."""
        bs, seq_len = series.shape[0], series.shape[1]
        missing_len = series_covar.shape[2] - seq_len

        # per-sample covariate availability mask: (B, C-1, covar_seq_len)
        series_covar = torch.nan_to_num(series_covar, nan=0.0)

        if missing_len != 0 or not covariates_complete or mask is not None:
            mask_covar = covariate_observed
            if mask_covar is None:
                mask_covar = torch.ones_like(series_covar[..., 0], dtype=torch.bool)
            if mask is not None:
                mask_series = mask.bool().reshape(bs, 1, seq_len)
            else:
                mask_series = torch.ones(bs, 1, seq_len, device=series.device, dtype=torch.bool)
            if missing_len > 0:
                mask_series = F.pad(mask_series, (0, missing_len), value=False)
                series = F.pad(series, (0, 0, 0, missing_len))
                coords = F.pad(coords, (0, 0, 0, missing_len))
            elif missing_len < 0:
                pad_len = -missing_len
                mask_covar = F.pad(mask_covar, (0, pad_len), value=False)
                series_covar = F.pad(series_covar, (0, 0, 0, pad_len))
                coords_covar = F.pad(coords_covar, (0, 0, 0, pad_len))
            mask = torch.cat([mask_series, mask_covar], dim=1)  # (B, C, seq_len)

        assert series.shape[1] == series_covar.shape[2] == coords.shape[1] == coords_covar.shape[2]

        return series, coords, series_covar, coords_covar, mask

    def forward(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        series_covar: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        target_coords: torch.Tensor | None = None,
        return_latent_only: bool = False,
        out_proj: nn.Linear | None = None,
        covariate_observed: torch.Tensor | None = None,
        covariates_complete: bool | None = None,
    ) -> torch.Tensor:
        """Encode observed series/covariates into latents and decode localized features at `target_coords`.

        Parameters
        ----------
        series : torch.Tensor
            Observed target context values of shape `(B, T_ctx, 1)`.
        coords : torch.Tensor
            Context timestamps of shape `(B, T_ctx, 1)`.
        series_covar : torch.Tensor, optional
            Covariate values of shape `(B, C_cov, T_cov, 1)`. May contain `NaN`s
            and have `T_cov != T_ctx` (aligned internally via `_pad`).
        coords_covar : torch.Tensor, optional
            Covariate timestamps of shape `(B, T_cov, 1)` or `(B, C_cov, T_cov, 1)`.
            Required when `series_covar` is provided.
        mask : torch.Tensor, optional
            Boolean observation mask for `series` of shape `(B, T_ctx)` (or `(B, T_ctx, 1)`),
            where `True` marks observed points and `False` masks out missing/padded positions.
        target_coords : torch.Tensor, optional
            Timestamps at which to decode localized features, of shape `(B, T_out, 1)`.
            Defaults to `coords` when `None`.
        return_latent_only : bool, default=False
            If `True`, skip the decoder cross-attention and return the processed latent tokens.
        out_proj : nn.Linear, optional
            Optional downstream linear projection (`to_tf_icl`) to fuse with `decoder_cross_attn.to_out`
            when `can_fuse_out_proj` is `True`.
        covariate_observed : torch.Tensor, optional
            Precomputed boolean availability mask `(B, C_cov, T_cov)` for `series_covar`.
            Mutually exclusive with `covariates_complete=True`; avoids host-side NaN checks.
        covariates_complete : bool, optional
            Set `True` when `series_covar` is guaranteed to have no missing values, enabling the
            shared-grid fast path without a host-device completeness sync.

        Returns
        -------
        torch.Tensor
            - `(B, num_latents, hidden_dim)` if `return_latent_only=True`,
            - `(B, T_out, out_proj.out_features)` if `out_proj` is provided and `can_fuse_out_proj=True`,
            - `(B, T_out, len(scales), mlp_feature_dim)` otherwise.
        """

        # Temporal attention gradients are sensitive to BF16 rounding of the encoded grid.
        use_bf16 = series.device.type == "cuda" and self._bf16_supported and not self.training
        shared_coords = False
        uniform_covar_mask = False

        if series_covar is None:
            if covariate_observed is not None or covariates_complete is not None:
                raise ValueError("Covariate availability requires series_covar")
            b, t = series.shape[0], series.shape[1]
            c = 1
            shared_coords = (b > 1) and (coords.stride(0) == 0)
            series_all = series  # (b, t, 1)
            coords_all = coords  # (b, t, 1)
            if mask is not None:
                mask = mask.bool().reshape(b, t)
            mask_3d = None
        else:
            assert coords_covar is not None
            b = series.shape[0]
            c_cov = series_covar.shape[1]
            c = 1 + c_cov
            # Check if target coords and covariate coords are shared across batch/channels
            coords_shared_b = (b == 1) or (coords.stride(0) == 0)
            cov_shared_b = (b == 1) or (coords_covar.stride(0) == 0)
            cov_shared_c = (coords_covar.ndim == 3) or (c_cov == 1) or (coords_covar.stride(1) == 0)
            shared_coords = coords_shared_b and cov_shared_b and cov_shared_c

            if coords_covar.ndim == 3:
                coords_covar = coords_covar.unsqueeze(1).expand(-1, c_cov, -1, -1)

            # Precomputed availability skips the device-to-host completeness check.
            if covariate_observed is not None:
                if (
                    covariate_observed.shape != series_covar.shape[:-1]
                    or covariate_observed.dtype != torch.bool
                    or covariate_observed.device != series_covar.device
                ):
                    raise ValueError("covariate_observed must be a boolean (B, C, T) tensor on the covariate device")
                if covariates_complete:
                    raise ValueError("Pass either covariate_observed or covariates_complete=True")
                series_covar = series_covar.masked_fill(~covariate_observed.unsqueeze(-1), 0.0)
                covariates_complete = False
            elif covariates_complete is not True:
                covariate_observed = ~series_covar[..., 0].isnan()
                if covariates_complete is None:
                    covariates_complete = bool(covariate_observed.all())

            # Without a custom mask or missing covariates, padding masks are shared.
            all_covar_observed = covariates_complete is True
            uniform_covar_mask = mask is None and all_covar_observed

            # pad to max_seq_len:
            series, coords, series_covar, coords_covar, mask = self._pad(
                series       = series,
                coords       = coords,
                series_covar = series_covar,
                coords_covar = coords_covar,
                mask         = mask,
                covariate_observed=covariate_observed,
                covariates_complete=all_covar_observed,
            )
            t = series.shape[1]
            series_all = torch.cat([series.unsqueeze(1), series_covar], dim=1) # (bs, C, seq_len, 1)
            coords_all = torch.cat([coords.unsqueeze(1), coords_covar], dim=1) # (bs, C, seq_len, 1)

            if mask is not None:
                assert mask.ndim == 3
                mask_3d = mask
                mask = rearrange(mask_3d, 'b c t -> (b c) t')
            else:
                mask_3d = None

            series_all = rearrange(series_all, 'b c t 1 -> (b c) t 1') # (bs x C, seq_len, 1)
            coords_all = rearrange(coords_all, 'b c t 1 -> (b c) t 1') # (bs x C, seq_len, 1)

        cross_attn_geo, cross_ff_geo = self.cross_attend_geo
        cross_attn, cross_ff = self.cross_attend_blocks
        geo_stochastic = self.training and getattr(cross_attn_geo.fn, "dropout", 0.0) > 0.0
        val_stochastic = self.training and getattr(cross_attn.fn, "dropout", 0.0) > 0.0

        can_rank2_val = (
            not val_stochastic
            and (cross_attn.fn.to_q.out_features // cross_attn.fn.heads) >= 2
        )
        use_shared_univar = (series_covar is None) and shared_coords and (mask is None) and not geo_stochastic
        use_shared_covar = (series_covar is not None) and shared_coords and uniform_covar_mask and not geo_stochastic
        use_rank2_val = (use_shared_univar or use_shared_covar) and can_rank2_val

        # Keep trigonometric NeRF encodings in FP32 for exact frequency precision;
        # deduplicate when all batch samples share the same coordinate grid.
        k_unique: torch.Tensor | None = None
        k: torch.Tensor | None = None
        if series_covar is None and shared_coords:
            k_unique = self.pos_encoding(coords[:1])             # (1, t, D_k)
            if not use_rank2_val:
                k = k_unique.expand(b, -1, -1)                   # (b, t, D_k)
        elif series_covar is not None and shared_coords:
            # At most 2 unique grids: padded target grid [0] and covariate grid [1]
            k_unique = self.pos_encoding(torch.cat([coords[:1], coords_covar[:1, 0]], dim=0))  # (2, t, D_k)
            if not use_rank2_val:
                k_tgt = k_unique[:1].unsqueeze(1).expand(b, 1, -1, -1)
                k_cov = k_unique[1:].unsqueeze(1).expand(b, c - 1, -1, -1)
                k = torch.cat([k_tgt, k_cov], dim=1).reshape(b * c, t, -1)
        else:
            k = self.pos_encoding(coords_all)                    # (bs x C, seq_len, D_k)

        # Compute multi-scale decoder queries in FP32 (deduplicated when stride(0) == 0)
        if not return_latent_only:
            tgt_coords = coords if target_coords is None else target_coords
            if tgt_coords.shape[0] > 1 and tgt_coords.stride(0) == 0:
                queries = self.pos_query(tgt_coords[:1]).expand(b, -1, -1, -1)
            else:
                queries = self.pos_query(tgt_coords)

        with torch.autocast(device_type=series.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            # 1/5 Geometry encoder + 2/5 Value encoder
            if use_shared_univar:
                assert k_unique is not None
                x1 = self.latents.unsqueeze(0)                              # (1, M, D)
                x1 = cross_attn_geo(x1, k=k_unique, v=k_unique, mask=None) + x1
                x1 = cross_ff_geo(x1) + x1
                if use_rank2_val:
                    x = self._val_xattn_rank2_shared(x1, k_unique, series_all, None, b, 1)
                else:
                    x = x1.expand(b, -1, -1)
                    v = self.lift_values(series_all)
                    x = cross_attn(x, k=k, v=v, mask=None) + x
            elif use_shared_covar:
                assert k_unique is not None
                x2 = self.latents.unsqueeze(0).expand(2, -1, -1)            # (2, M, D)
                mask2 = torch.stack([mask_3d[0, 0], mask_3d[0, 1]], dim=0) if mask_3d is not None else None
                x2 = cross_attn_geo(x2, k=k_unique, v=k_unique, mask=mask2) + x2
                x2 = cross_ff_geo(x2) + x2                                  # (2, M, D)
                if use_rank2_val:
                    x = self._val_xattn_rank2_shared(x2, k_unique, series_all, mask2, b, c)
                else:
                    x_tgt = x2[:1].unsqueeze(1).expand(b, 1, -1, -1)
                    x_cov = x2[1:].unsqueeze(1).expand(b, c - 1, -1, -1)
                    x = torch.cat([x_tgt, x_cov], dim=1).reshape(b * c, self.num_latents, -1)
                    v = self.lift_values(series_all)
                    x = cross_attn(x, k=k, v=v, mask=mask) + x
            else:
                assert k is not None
                x = repeat(self.latents, "n d -> b n d", b=b * c)
                x = cross_attn_geo(x, k=k, v=k, mask=mask) + x
                x = cross_ff_geo(x) + x
                if can_rank2_val:
                    x = self._val_xattn_rank2_irregular(x, k, series_all, mask)
                else:
                    v = self.lift_values(series_all)
                    x = cross_attn(x, k=k, v=v, mask=mask) + x

            x = cross_ff(x) + x

            # 3/5 Process in latent space + 4/5 Cross-attend the channels
            x = self._process_latents_fn(x, b, c)

            if return_latent_only:
                return x.to(series.dtype)

            # 5/5 Cross-attn with target coords to get decoder features
            if out_proj is not None and self.can_fuse_out_proj:
                return self._decode_fused_proj(queries, x, out_proj)

            latents = self.decoder_cross_attn(queries, context=x)   # (bs, target_seq_len, num_bandwidth, mlp_feature_dim)

        return latents.to(series.dtype)
