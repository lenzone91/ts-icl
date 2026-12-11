"""Learn how target values and residuals vary with known covariates."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .layers import (
    FeedForward,
    PreNormSelfBlock,
    ScalarValueEncoding,
    VariableAttention2D,
    across_channels,
)
from .temporal import _causal_local_level


def _correlation_features(x, target, residual, observed):
    """Measure each covariate's association with the target before and after removing seasonality."""
    weights = observed.float().unsqueeze(-1)
    count = weights.sum(dim=1, keepdim=True)

    def center(values):
        values = values.float()
        mean = (weights * values).sum(dim=1, keepdim=True) / count.clamp_min(1)
        delta = (values - mean) * weights
        norm = (delta.square().sum(dim=1, keepdim=True) + 1e-6).sqrt()
        return delta, norm

    dx, norm_x = center(x)

    def correlation(values):
        dy, norm_y = center(values)
        dot = (dx * dy).sum(dim=1, keepdim=True)
        return (dot / (norm_x * norm_y)).clamp(-1, 1)

    return torch.cat((correlation(target), correlation(residual), count / x.shape[1]), dim=-1)


def _chronological_order(times: torch.Tensor) -> torch.Tensor | None:
    """Skip ordered forecasts. Otherwise use a stable linear-time radix sort of float32 times."""
    if not (times[:, 1:] < times[:, :-1]).any():
        return None

    # IEEE floats increase in bit order for positives and decrease for negatives.
    # Reverse the lower bits of negative values to get signed integer sort keys.
    bits = times.detach().cpu().contiguous().numpy().view("int32")
    keys = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return torch.from_numpy(keys.argsort(axis=1, kind="stable")).to(times.device)


class FunctionalCovariateBranch(nn.Module):
    """Bind historical targets to covariate values and apply the learned response at future queries."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ff: int,
        num_func_latents: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.M = num_func_latents
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        var_nhead = max(1, nhead // 2)

        # Pair narrow and broad value kernels at each recency scale.
        # Remaining heads attend globally, without a time penalty.
        n_pairs = max(1, nhead // 2)
        n_rec_pairs = max(1, n_pairs - 1)
        pair_taus = torch.logspace(math.log10(24.0), math.log10(1024.0), n_rec_pairs, dtype=torch.float32)
        if n_pairs > 1:
            init_taus = pair_taus.repeat_interleave(2)  # e.g. [24, 24, 168, 168, 1024, 1024] (+ 2 global)
        else:
            init_taus = pair_taus
        self.n_rec_heads = int(init_taus.numel())
        self.recency_log_tau = nn.Parameter(init_taus.log())

        init_gammas = torch.tensor([14.0 if (h % 2 == 0) else 2.5 for h in range(nhead)], dtype=torch.float32)
        self.enc_val_log_gamma = nn.Parameter(init_gammas.log())
        self.dec_val_log_gamma = nn.Parameter(init_gammas.log())

        self.val_enc = ScalarValueEncoding(d_model)
        self.temp_cov_proj = nn.Sequential(
            nn.Linear(12, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.normal_(self.temp_cov_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.temp_cov_proj[-1].bias)

        self.tgt_bind_enc = ScalarValueEncoding(d_model)
        self.res_bind_enc = ScalarValueEncoding(d_model)
        self.corr_cue_proj = nn.Linear(3, d_model)

        grid = torch.linspace(-3.2, 3.2, num_func_latents, dtype=torch.float32).view(1, num_func_latents, 1)
        self.register_buffer("val_grid", grid, persistent=False)
        self.proto_offset = nn.Parameter(torch.randn(1, num_func_latents, d_model) * 0.05)

        self.enc_norm_q = nn.LayerNorm(d_model)
        self.enc_norm_k = nn.LayerNorm(d_model)
        self.enc_norm_v = nn.LayerNorm(d_model)
        self.enc_q = nn.Linear(d_model, d_model, bias=False)
        self.enc_k = nn.Linear(d_model, d_model, bias=False)
        self.enc_v = nn.Linear(d_model, d_model, bias=False)
        self.enc_out = nn.Linear(d_model, d_model, bias=False)
        self.enc_ff_norm = nn.LayerNorm(d_model)
        self.enc_ff = FeedForward(d_model, d_ff, dropout=dropout)

        self.proc_self = PreNormSelfBlock(d_model, nhead, d_ff, dropout=dropout)
        self.proc_var = VariableAttention2D(d_model, nhead=var_nhead, dropout=dropout)
        self.proc_ln = nn.LayerNorm(d_model)

        self.dec_norm_q = nn.LayerNorm(d_model)
        self.dec_norm_kv = nn.LayerNorm(d_model)
        self.dec_q = nn.Linear(d_model, d_model, bias=False)
        self.dec_k = nn.Linear(d_model, d_model, bias=False)
        self.dec_v = nn.Linear(d_model, d_model, bias=False)
        self.dec_out = nn.Linear(d_model, d_model, bias=False)
        self.dec_ff_norm = nn.LayerNorm(d_model)
        self.dec_ff = FeedForward(d_model, d_ff, dropout=dropout)

        self.fuse_var1 = VariableAttention2D(d_model, nhead=var_nhead, dropout=dropout)
        self.fuse_ff1_norm = nn.LayerNorm(d_model)
        self.fuse_ff1 = FeedForward(d_model, d_ff, dropout=dropout)
        self.fuse_var2 = VariableAttention2D(d_model, nhead=var_nhead, dropout=dropout)
        self.fuse_ff2_norm = nn.LayerNorm(d_model)
        self.fuse_ff2 = FeedForward(d_model, d_ff, dropout=dropout)
        self.film_gate = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.film_gate.weight)
        nn.init.zeros_(self.film_gate.bias)

    @staticmethod
    def _extract_temporal_cov_feats(
        cov: torch.Tensor,
        times: torch.Tensor,
    ) -> torch.Tensor:
        """Return (B*C, T+H, 12) features in input order, using median-step time.

        Only the covariates are reordered. A lead uses a known covariate,
        never a future target. Missing endpoints and zero durations give
        zero pair features. EMAs skip missing values but still age across gaps.
        """
        B, C, length, _ = cov.shape
        times = times.squeeze(-1).float()
        order = _chronological_order(times)
        if order is not None:
            times = times.gather(1, order)
            cov = cov.gather(2, order[:, None, :, None].expand_as(cov))

        t = across_channels(times.unsqueeze(-1), C)
        x = cov.reshape(B * C, length, 1).float()
        observed = torch.isfinite(x)
        x = torch.where(observed, x, 0.0)

        def changes(k: int) -> tuple[torch.Tensor, ...]:
            # Positive k looks back, negative k looks ahead. Orient both forward in time.
            left, right = slice(None, -abs(k)), slice(abs(k), None)
            dt = t[:, right] - t[:, left]
            valid = observed[:, left] & observed[:, right] & (dt > 0)
            dx = torch.where(valid, x[:, right] - x[:, left], 0.0)
            dt = torch.where(valid, dt, 0.0)
            pad = (0, 0, max(k, 0), max(-k, 0))
            return tuple(F.pad(v, pad)[:, :length] for v in (dx, dx / dt.clamp_min(1e-6), dt.log1p()))

        def deviation(tau: float) -> torch.Tensor:
            level = _causal_local_level(x, t, observed.squeeze(-1), tau)
            return torch.where(observed, level - x, 0.0)

        features = [x, *changes(1), *changes(6), *changes(-1), deviation(6), deviation(24)]
        out = torch.cat(features, dim=-1).clamp(-10, 10).to(cov.dtype)
        if order is not None:
            indices = order[:, None, :, None].expand(B, C, length, out.size(-1)).flatten(0, 1)
            out = torch.empty_like(out).scatter(1, indices, out)
        return out

    def _xattn_encode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_mask: torch.Tensor,
        x_ctx: torch.Tensor,
        t_step_ctx: torch.Tensor,
    ) -> torch.Tensor:
        N, Nq, D = q.shape
        Nkv = k.shape[1]
        qh = self.enc_q(self.enc_norm_q(q)).view(N, Nq, self.nhead, self.head_dim).transpose(1, 2)
        kh = self.enc_k(self.enc_norm_k(k)).view(N, Nkv, self.nhead, self.head_dim).transpose(1, 2)
        vh = self.enc_v(self.enc_norm_v(v)).view(N, Nkv, self.nhead, self.head_dim).transpose(1, 2)

        safe = kv_mask
        all_f = ~safe.any(dim=1, keepdim=True)
        if all_f.any():
            safe = safe.clone()
            safe[:, :1] = safe[:, :1] | all_f

        gammas = self.enc_val_log_gamma.exp().clamp(0.25, 32.0).view(1, self.nhead, 1, 1)
        v_dist = (self.val_grid.float() - x_ctx.float().transpose(1, 2)).abs()
        attn_bias = (-gammas * v_dist.unsqueeze(1)).clamp(min=-25.0, max=0.0)

        rec_rates = 1.0 / self.recency_log_tau.exp().clamp(6.0, 4096.0)
        if self.n_rec_heads < self.nhead:
            zeros = torch.zeros(self.nhead - self.n_rec_heads, device=rec_rates.device, dtype=rec_rates.dtype)
            rates = torch.cat([rec_rates, zeros], dim=0)
        else:
            rates = rec_rates
        t_neg = t_step_ctx.float().squeeze(-1).clamp(max=0.0)
        rec_bias = (t_neg[:, None, None, :] * rates.view(1, self.nhead, 1, 1)).clamp(min=-20.0, max=0.0)
        attn_bias = attn_bias + rec_bias

        if all_f.any():
            attn_bias = torch.where(all_f[:, None, None, :], torch.zeros_like(attn_bias), attn_bias)
        attn_bias = attn_bias.masked_fill(~safe[:, None, None, :], -1e4)

        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=attn_bias.to(qh.dtype), dropout_p=self.dropout if self.training else 0.0
        )
        return self.enc_out(out.transpose(1, 2).reshape(N, Nq, D))

    def _xattn_decode(self, q: torch.Tensor, kv: torch.Tensor, x_fut: torch.Tensor) -> torch.Tensor:
        N, H, D = q.shape
        M = kv.shape[1]
        qh = self.dec_q(self.dec_norm_q(q)).view(N, H, self.nhead, self.head_dim).transpose(1, 2)
        kv_n = self.dec_norm_kv(kv)
        kh = self.dec_k(kv_n).view(N, M, self.nhead, self.head_dim).transpose(1, 2)
        vh = self.dec_v(kv_n).view(N, M, self.nhead, self.head_dim).transpose(1, 2)

        gammas = self.dec_val_log_gamma.exp().clamp(0.25, 32.0).view(1, self.nhead, 1, 1)
        v_dist = (x_fut.float() - self.val_grid.float().transpose(1, 2)).abs()
        attn_bias = (-gammas * v_dist.unsqueeze(1)).clamp(min=-25.0, max=0.0)
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=attn_bias.to(qh.dtype), dropout_p=self.dropout if self.training else 0.0
        )
        return self.dec_out(out.transpose(1, 2).reshape(N, H, D))

    def forward(
        self,
        q_target: torch.Tensor,
        y_ctx_asinh: torch.Tensor,
        y_res_ctx: torch.Tensor,
        cov_ctx_asinh: torch.Tensor,
        cov_fut_asinh: torch.Tensor,
        t_step_ctx: torch.Tensor,
        t_step_fut: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse temporal, sharp-kernel, residual-bound covariate functions into `q_target (B, T_q, D)`."""
        B, C, T_ctx, _ = cov_ctx_asinh.shape
        H = cov_fut_asinh.shape[2]
        D = self.d_model

        ctx_obs = torch.isfinite(cov_ctx_asinh[..., 0])
        pair_obs = ctx_obs & tgt_mask.unsqueeze(1) if tgt_mask is not None else ctx_obs
        fut_obs = torch.isfinite(cov_fut_asinh[..., 0])

        c_ctx_safe = torch.where(ctx_obs.unsqueeze(-1), cov_ctx_asinh, torch.zeros_like(cov_ctx_asinh))
        c_fut_safe = torch.where(fut_obs.unsqueeze(-1), cov_fut_asinh, torch.zeros_like(cov_fut_asinh))

        features = self._extract_temporal_cov_feats(
            torch.cat((cov_ctx_asinh, cov_fut_asinh), dim=2),
            torch.cat((t_step_ctx, t_step_fut), dim=1),
        )
        f_ctx, f_fut = features.split((T_ctx, H), dim=1)

        c_ctx_flat = c_ctx_safe.reshape(B * C, T_ctx, 1)
        c_fut_flat = c_fut_safe.reshape(B * C, H, 1)
        pair_flat = pair_obs.reshape(B * C, T_ctx)

        # Keys describe covariate states. Values attach the observed target response
        # and its residual so similar states can retrieve both at prediction time.
        k_tok = self.val_enc(c_ctx_flat) + self.temp_cov_proj(f_ctx)
        y_bind = across_channels(self.tgt_bind_enc(y_ctx_asinh), C)
        r_bind = across_channels(self.res_bind_enc(y_res_ctx), C)
        v_tok = k_tok + y_bind + r_bind

        cues = _correlation_features(
            c_ctx_flat, across_channels(y_ctx_asinh, C), across_channels(y_res_ctx, C), pair_flat
        )
        corr_cue = self.corr_cue_proj(cues.to(k_tok.dtype))

        t_step_flat = across_channels(t_step_ctx, C)
        # Compress the history into a fixed set of value prototypes per channel.
        protos = (self.val_enc(self.val_grid.to(k_tok.dtype)) + self.proto_offset.to(k_tok.dtype)).expand(B * C, -1, -1)
        if self.training and torch.is_grad_enabled() and (B * C * T_ctx > 16384):
            enc_out = checkpoint(
                self._xattn_encode, protos, k_tok, v_tok, pair_flat, c_ctx_flat, t_step_flat, use_reentrant=False
            )
        else:
            enc_out = self._xattn_encode(protos, k_tok, v_tok, pair_flat, c_ctx_flat, t_step_flat)
        z = protos + enc_out
        z = z + self.enc_ff(self.enc_ff_norm(z)) + corr_cue

        ch_has_ctx = pair_obs.any(dim=2, keepdim=True)
        ch_valid = ch_has_ctx.expand(B, C, self.M)
        z = self.proc_self(z)
        z = self.proc_ln(
            self.proc_var(z.view(B, C, self.M, D), target_only=False, kv_mask=ch_valid).reshape(B * C, self.M, D)
        )

        q_fut = self.val_enc(c_fut_flat) + self.temp_cov_proj(f_fut)
        h_fut = q_fut + self._xattn_decode(q_fut, z, x_fut=c_fut_flat)
        h_fut = (h_fut + self.dec_ff(self.dec_ff_norm(h_fut))).view(B, C, H, D)

        # A query needs both a known value and historical evidence for its channel.
        eff_fut_obs = fut_obs & ch_has_ctx
        x_all = torch.cat([q_target.unsqueeze(1), h_fut], dim=1)
        tgt_ok = torch.ones((B, 1, H), dtype=torch.bool, device=q_target.device)
        var_mask = torch.cat([tgt_ok, eff_fut_obs], dim=1)

        x_all = self.fuse_var1(x_all, target_only=False, kv_mask=var_mask)
        x_all = x_all + self.fuse_ff1(self.fuse_ff1_norm(x_all))
        fused = self.fuse_var2(x_all, target_only=True, kv_mask=var_mask)[:, 0]
        fused = fused + self.fuse_ff2(self.fuse_ff2_norm(fused))
        return (1.0 + torch.tanh(self.film_gate(fused))) * q_target + fused
