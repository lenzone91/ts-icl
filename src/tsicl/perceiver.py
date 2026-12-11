"""Perceiver forecaster for continuous time series."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .covariates import FunctionalCovariateBranch
from .layers import (
    PreNormCrossBlock,
    PreNormSelfBlock,
    ScalarValueEncoding,
    VariableAttention2D,
    across_channels,
)
from .temporal import (
    BandFourierEncoding,
    CausalMultiScaleEMA,
    CausalPhaseFoldingBank,
    GatedCausalGaborBank,
    _causal_local_level,
    _log_step_coord,
    compute_step_coords,
)


@dataclass
class PerceiverConfig:
    """Shape, quantile and forecast limits of the Perceiver checkpoint."""

    d_model: int = 512
    nhead: int = 8
    d_ff: int = 2048
    num_latents: int = 96
    num_latent_layers: int = 4
    dropout: float = 0.0
    start_quantile: float = 0.01
    end_quantile: float = 0.99
    nb_quantiles: int = 99
    max_context_length: int = 8192
    max_target_length: int = 720


class Perceiver(nn.Module):
    """Forecast quantiles from temporal and spectral latents and aligned covariates."""

    def __init__(self, cfg: PerceiverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        var_nhead = max(1, cfg.nhead // 2)

        self.m_low = max(4, cfg.num_latents // 3)
        self.m_mid = max(4, (cfg.num_latents - self.m_low) // 2)
        self.m_high = max(4, cfg.num_latents - self.m_low - self.m_mid)
        self.m_tot = self.m_low + self.m_mid + self.m_high
        self.m_func = self.m_low

        self.val_enc = ScalarValueEncoding(d)
        self.tgt_bind_enc = ScalarValueEncoding(d)
        self.wave_val_enc = ScalarValueEncoding(d)
        self.role_emb = nn.Parameter(torch.randn(3, d) * 0.2)
        self.missing_channel_emb = nn.Parameter(torch.randn(1, 1, d) * 0.05)

        # Group 1: Scale-balanced physical log-step recency + exact multi-scale causal EMA level anchors
        self.low_time_enc = BandFourierEncoding(d, min_cycles=0.25, max_cycles=4.0, num_bands=16, include_linear_t=True)
        self.trend_proj = nn.Linear(1, d, bias=False)
        nn.init.normal_(self.trend_proj.weight, std=0.05)
        self.low_latents = nn.Parameter(torch.randn(1, self.m_low, d) * 0.05)
        anchors = torch.linspace(-1.0, 0.0, self.m_low, dtype=torch.float32).view(1, self.m_low, 1)
        self.register_buffer("low_anchors", anchors, persistent=False)
        self.low_enc = PreNormCrossBlock(d, cfg.nhead, cfg.d_ff, dropout=cfg.dropout, use_temporal_bias=True)
        self.low_enc_ln = nn.LayerNorm(d)
        self.low_dec = PreNormCrossBlock(d, cfg.nhead, cfg.d_ff, dropout=cfg.dropout, use_temporal_bias=True)
        self.low_dec_ln = nn.LayerNorm(d)
        self.ema_anchor = CausalMultiScaleEMA(d)

        # Group 2: Strictly gated Constant-Q Gabor Banks + Causal Phase-Folding Bank
        self.mid_bank = GatedCausalGaborBank(
            d, num_latents=self.m_mid, min_period=36.0, max_period=2048.0, init_q_cycles=5.0
        )
        self.high_bank = GatedCausalGaborBank(
            d, num_latents=self.m_high, min_period=2.0, max_period=36.0, init_q_cycles=8.0
        )
        # Scale the kernel concentration with bin density to resolve shorter phase features.
        mid_bins = 168
        self.phase_bank = CausalPhaseFoldingBank(d, m_phi_mid=mid_bins, mid_kappa_scale=(mid_bins / 56) ** 2)

        # Joint 2D latent processor over [Low || Mid || High] across channels (O(1) in T)
        self.var_blocks = nn.ModuleList(
            [VariableAttention2D(d, nhead=var_nhead, dropout=cfg.dropout) for _ in range(cfg.num_latent_layers)]
        )
        self.lat_blocks = nn.ModuleList(
            [PreNormSelfBlock(d, cfg.nhead, cfg.d_ff, dropout=cfg.dropout) for _ in range(cfg.num_latent_layers)]
        )
        self.lat_ln = nn.LayerNorm(d)

        # Group 3: Functional covariate branch
        d_ff_func = max(d, cfg.d_ff // 2)
        self.func_branch = FunctionalCovariateBranch(
            d, cfg.nhead, d_ff_func, num_func_latents=self.m_func, dropout=cfg.dropout
        )

        self.out_ln = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, cfg.nb_quantiles),
        )
        self.start_quantile = cfg.start_quantile
        self.end_quantile = cfg.end_quantile
        self.nb_quantiles = cfg.nb_quantiles

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        future_coords: torch.Tensor,
        *,
        mask: torch.Tensor,
        series_covar: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict raw asinh quantiles for the prepared future grid (B, H, 1).

        The pipeline supplies normalized target history, a boolean observation
        mask (B, T) and zeros at masked target positions. Aligned covariates
        have T past-only values or T + H known or mixed values.
        """
        B, T_ctx, _ = series.shape
        T_q = future_coords.shape[1]
        D = self.cfg.d_model

        # Each channel gets the same latent layout: time anchors, mid band, high band.
        y_asinh = torch.asinh(series)
        tgt_val = self.val_enc(y_asinh) + self.role_emb[0]
        tgt_val = tgt_val * mask.unsqueeze(-1).to(tgt_val.dtype)

        t_step_ctx, t_step_fut, t_norm_ctx, t_norm_fut = compute_step_coords(coords, future_coords)
        psi_ctx = _log_step_coord(t_step_ctx)
        psi_fut = _log_step_coord(t_step_fut)
        low_c = self.low_anchors.to(psi_ctx.dtype).expand(B, -1, -1)
        low_t_ctx = self.low_time_enc(psi_ctx) + self.trend_proj(t_norm_ctx.to(tgt_val.dtype))

        ema_emb = self.ema_anchor(y_asinh, t_step_ctx, mask=mask)
        z_t_low = self.low_enc_ln(
            self.low_enc(
                (self.low_latents + self.role_emb[0].view(1, 1, -1)).expand(B, -1, -1).to(tgt_val.dtype),
                low_t_ctx + tgt_val,
                kv_mask=mask,
                q_coords=low_c,
                kv_coords=psi_ctx,
            )
            + ema_emb
        )
        z_t_mid, raw_mid = self.mid_bank.encode(tgt_val, t_step_ctx, mask=mask, y_scalar=y_asinh)
        z_t_high, raw_high = self.high_bank.encode(tgt_val, t_step_ctx, mask=mask, y_scalar=y_asinh)
        z_tgt = torch.cat([z_t_low, z_t_mid, z_t_high], dim=1)
        cov_ctx_a: torch.Tensor | None = None
        cov_fut_a: torch.Tensor | None = None

        if series_covar is not None and series_covar.shape[1] > 0:
            C, T_cov = series_covar.shape[1], series_covar.shape[2]
            cov_asinh = torch.asinh(series_covar)
            if T_cov not in (T_ctx, T_ctx + T_q):
                raise ValueError(f"Expected {T_ctx} or {T_ctx + T_q} covariate points, got {T_cov}.")
            cov_ctx_a = cov_asinh[:, :, :T_ctx]
            cov_ctx_obs = torch.isfinite(cov_ctx_a[..., 0])
            cov_ctx_safe = torch.where(cov_ctx_obs.unsqueeze(-1), cov_ctx_a, torch.zeros_like(cov_ctx_a))

            y_bind = self.tgt_bind_enc(y_asinh)
            y_bind = y_bind * mask.unsqueeze(-1).to(y_bind.dtype)
            cov_ctx_val = (
                self.val_enc(cov_ctx_safe)
                + y_bind.unsqueeze(1) * cov_ctx_obs.unsqueeze(-1).to(y_bind.dtype)
                + self.role_emb[1]
            ).reshape(B * C, T_ctx, D)

            obs_flat = cov_ctx_obs.reshape(B * C, T_ctx)
            t_step_c = across_channels(t_step_ctx, C)
            psi_c = across_channels(psi_ctx, C)
            low_c_cov = across_channels(low_c, C)
            low_t_cov = across_channels(low_t_ctx, C)

            z_c_low = self.low_enc_ln(
                self.low_enc(
                    (self.low_latents + self.role_emb[1].view(1, 1, -1)).expand(B * C, -1, -1).to(cov_ctx_val.dtype),
                    low_t_cov + cov_ctx_val,
                    kv_mask=obs_flat,
                    q_coords=low_c_cov,
                    kv_coords=psi_c,
                )
            )
            z_c_mid, _ = self.mid_bank.encode(cov_ctx_val, t_step_c, mask=obs_flat)
            z_c_high, _ = self.high_bank.encode(cov_ctx_val, t_step_c, mask=obs_flat)
            z_cov = torch.cat([z_c_low, z_c_mid, z_c_high], dim=1).view(B, C, self.m_tot, D)
            ch_valid = cov_ctx_obs.any(dim=2, keepdim=True).expand(B, C, self.m_tot)
            empty_ch = ~ch_valid
            if empty_ch.any():
                z_cov = torch.where(
                    empty_ch.unsqueeze(-1), self.missing_channel_emb.to(z_cov.dtype).unsqueeze(1), z_cov
                )
            Z = torch.cat([z_tgt.unsqueeze(1), z_cov], dim=1)
            lat_var_mask: torch.Tensor | None = torch.cat(
                [torch.ones((B, 1, self.m_tot), dtype=torch.bool, device=series.device), ch_valid], dim=1
            )

            if T_cov == T_ctx + T_q:
                cov_fut_a = cov_asinh[:, :, T_ctx:]
        else:
            Z = z_tgt.unsqueeze(1)
            lat_var_mask = None

        # Channel zero is the target. Other channels contribute through attention.
        zt = self._mix_latents(Z, lat_var_mask)

        # Decode the three latent groups at each query time, then add the folded seasonal template.
        low_t_fut = self.low_time_enc(psi_fut) + self.trend_proj(t_norm_fut.to(zt.dtype))
        q_low = self.low_dec_ln(
            self.low_dec(
                low_t_fut + self.role_emb[2],
                zt[:, : self.m_low],
                q_coords=psi_fut,
                kv_coords=low_c,
            )
            + ema_emb
        )
        q_mid, yw_mid = self.mid_bank.decode(zt[:, self.m_low : self.m_low + self.m_mid], raw_mid, t_step_fut)
        q_high, yw_high = self.high_bank.decode(zt[:, self.m_low + self.m_mid :], raw_high, t_step_fut)
        q = q_low + q_mid + q_high
        if yw_mid is not None and yw_high is not None:
            y_wave = (yw_mid + yw_high).clamp(-10.0, 10.0)
            q = q + self.wave_val_enc(y_wave.to(q.dtype))

        z_summary = zt.mean(dim=1)
        q_phase, y_phase_ctx = self.phase_bank(
            y_asinh,
            t_step_ctx,
            t_step_fut,
            mask,
            self.high_bank.omega,
            raw_high,
            self.mid_bank.omega,
            raw_mid,
            z_summary,
        )
        q = q + q_phase

        # Past-only channels already contributed above. Known query values also condition each prediction.
        if cov_ctx_a is not None and cov_fut_a is not None:
            # The temporal branch still sees the original level. Keep absolute
            # covariate values as keys so a response can depend on their level.
            y_bind = y_asinh - _causal_local_level(y_asinh, t_step_ctx, mask)
            y_res_ctx = (y_bind - y_phase_ctx.detach().to(y_asinh.dtype)).clamp(-10.0, 10.0)
            q = self.func_branch(
                q,
                y_bind,
                y_res_ctx,
                cov_ctx_a,
                cov_fut_a,
                tgt_mask=mask,
                t_step_ctx=t_step_ctx,
                t_step_fut=t_step_fut,
            )

        return self.head(self.out_ln(q))

    def _mix_latents(self, Z: torch.Tensor, lat_var_mask: torch.Tensor | None) -> torch.Tensor:
        """Alternate attention across channels and across latent positions, then read the target."""
        B, K, _, D = Z.shape
        use_ckpt = self.training and torch.is_grad_enabled() and (B * K * self.m_tot > 4096)
        for va, lb in zip(self.var_blocks, self.lat_blocks):
            # Bind the current layers so checkpoint recomputation uses the same pair.
            def _run_lat(x_in: torch.Tensor, _va=va, _lb=lb) -> torch.Tensor:
                x = _va(x_in, target_only=False, kv_mask=lat_var_mask) if K > 1 else x_in
                return _lb(x.reshape(B * K, self.m_tot, D)).view(B, K, self.m_tot, D)

            Z = checkpoint(_run_lat, Z, use_reentrant=False) if use_ckpt else _run_lat(Z)

        return self.lat_ln(Z)[:, 0]
