"""Perceiver forecaster for continuous time series."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .covariates import FutureEncoder, TargetBlock
from .layers import (
    PreNormCrossBlock,
    ScalarValueEncoding,
    across_channels,
    ordered_quantiles,
)
from .temporal import (
    BandFourierEncoding,
    CausalMultiScaleEMA,
    CausalPhaseFoldingBank,
    GatedCausalGaborBank,
    TimeGrid,
)


@dataclass
class PerceiverConfig:
    """Shape, quantile and forecast limits of the Perceiver checkpoint."""

    d_model: int = 512
    nhead: int = 8
    d_ff: int = 1280
    num_latents: int = 96
    num_future_latents: int = 32
    num_latent_layers: int = 4
    dropout: float = 0.0
    start_quantile: float = 0.01
    end_quantile: float = 0.99
    nb_quantiles: int = 99
    max_context_length: int = 8192
    max_target_length: int = 720

    latent_checkpoint_threshold: int = 4096
    phase_checkpoint_threshold: int = 4096

    def __post_init__(self):
        if self.num_future_latents < 1 or self.num_latents < 12 or self.num_latent_layers < 1:
            raise ValueError("Expected at least 12 history latents, one future latent and one target block.")
        if self.nb_quantiles < 1 or not 0 <= self.start_quantile <= self.end_quantile <= 1:
            raise ValueError("Expected a nonempty quantile grid in [0, 1].")
        if self.nb_quantiles > 1 and self.start_quantile == self.end_quantile:
            raise ValueError("Multiple quantiles require distinct endpoints.")
        if any(
            type(n) is not int or n < 0
            for n in (
                self.latent_checkpoint_threshold,
                self.phase_checkpoint_threshold,
            )
        ):
            raise ValueError("Checkpoint thresholds must be nonnegative integers.")


class Perceiver(nn.Module):
    """Forecast quantiles from temporal and spectral latents and aligned covariates."""

    def __init__(self, cfg: PerceiverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.m_low = cfg.num_latents // 3
        self.m_mid = (cfg.num_latents - self.m_low) // 2
        self.m_high = cfg.num_latents - self.m_low - self.m_mid
        self.m_tot = cfg.num_latents

        basis = nn.Linear(1, 64)
        self.val_enc = ScalarValueEncoding(d, basis)
        self.tgt_bind_enc = ScalarValueEncoding(d, basis)
        self.wave_val_enc = ScalarValueEncoding(d, basis)
        self.role_emb = nn.Parameter(torch.randn(3, d) * 0.2)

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
            d,
            num_latents=self.m_mid,
            min_period=36.0,
            max_period=2048.0,
            init_q_cycles=5.0,
        )
        self.high_bank = GatedCausalGaborBank(
            d,
            num_latents=self.m_high,
            min_period=2.0,
            max_period=36.0,
            init_q_cycles=8.0,
            include_max=False,
        )
        # Scale the kernel concentration with bin density to resolve shorter phase features.
        mid_bins = 168
        self.phase_bank = CausalPhaseFoldingBank(
            d,
            scalar_basis=basis,
            m_phi_mid=mid_bins,
            m_phi_high=32,
            checkpoint_threshold=cfg.phase_checkpoint_threshold,
            mid_kappa_scale=(mid_bins / 56) ** 2,
        )

        self.future_encoder = FutureEncoder(cfg.num_future_latents, d, cfg.nhead, cfg.d_ff, cfg.dropout)
        self.lat_blocks = nn.ModuleList(
            TargetBlock(d, cfg.nhead, cfg.d_ff, cfg.dropout) for _ in range(cfg.num_latent_layers)
        )
        self.lat_ln = nn.LayerNorm(d)

        self.out_ln = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, cfg.nb_quantiles),
        )
        self.start_quantile = cfg.start_quantile
        self.end_quantile = cfg.end_quantile
        self.nb_quantiles = cfg.nb_quantiles
        step = (cfg.end_quantile - cfg.start_quantile) / max(cfg.nb_quantiles - 1, 1)
        self.quantile_anchor = min(
            range(cfg.nb_quantiles),
            key=lambda i: abs(cfg.start_quantile + i * step - 0.5),
        )
        # At zero logits, softplus(0) * spacing gives a slope of 3 in asinh space.
        self.gap_scale = 3.0 * step / math.log(2)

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
        batch, length, _ = series.shape
        context, queries = TimeGrid.from_coords(coords, future_coords)
        y = torch.asinh(series)
        values = self.val_enc(y) + self.role_emb[0]
        values = values * mask.unsqueeze(-1).to(values.dtype)
        anchors = self.low_anchors.to(context.log_steps.dtype).expand(batch, -1, -1)
        time_tokens = self.low_time_enc(context.log_steps) + self.trend_proj(context.normalized.to(values.dtype))
        ema = self.ema_anchor(y, context.steps, mask=mask)
        target, mid, high = self._encode_channels(
            values,
            mask,
            context.steps,
            context.log_steps,
            anchors,
            time_tokens,
            scalar=y,
            ema=ema,
        )

        query_time = self.low_time_enc(queries.log_steps) + self.trend_proj(queries.normalized.to(values.dtype))
        past = past_mask = future = future_mask = None
        if series_covar is not None and series_covar.shape[1] > 0:
            total = series_covar.shape[2]
            if total not in (length, length + queries.steps.shape[1]):
                raise ValueError("Covariates must cover the history or the history plus the full horizon.")
            cov = torch.asinh(series_covar)
            history, valid = self._encode_covariates(cov[:, :, :length], y, mask, context, anchors, time_tokens)
            past = history.flatten(1, 2)
            past_mask = valid.unsqueeze(-1).expand(-1, -1, self.m_tot).flatten(1, 2)
            if total > length:
                known = cov[:, :, length:]
                observed = torch.isfinite(known[..., 0])
                # Shared time and value encodings keep the two memories on the same scale.
                tokens = self.val_enc(known.masked_fill(~observed.unsqueeze(-1), 0)) + query_time.unsqueeze(1)
                bound = self.future_encoder(tokens, observed, queries.steps, history)
                available = valid & observed.any(dim=2)
                future_mask = available.unsqueeze(-1).expand(-1, -1, bound.shape[2]).flatten(1, 2)
                future = bound.flatten(1, 2)

        for block in self.lat_blocks:
            if self.training and torch.is_grad_enabled() and batch * self.m_tot >= self.cfg.latent_checkpoint_threshold:
                target = checkpoint(
                    block,
                    target,
                    past,
                    past_mask,
                    future,
                    future_mask,
                    use_reentrant=False,
                )
            else:
                target = block(target, past, past_mask, future, future_mask)
        q = self._decode(
            self.lat_ln(target),
            y,
            mask,
            context,
            queries,
            query_time,
            anchors,
            ema,
            mid,
            high,
        )
        raw = self.head(self.out_ln(q))
        return ordered_quantiles(raw, self.quantile_anchor, self.gap_scale)

    def _encode_channels(
        self,
        values,
        mask,
        steps,
        log_steps,
        anchors,
        time_tokens,
        *,
        scalar=None,
        ema=None,
    ):
        """Share the three banks. Only the target needs an EMA anchor and scalar spectra."""
        role = 0 if scalar is not None else 1
        queries = (self.low_latents + self.role_emb[role]).expand(values.shape[0], -1, -1).to(values.dtype)
        low = self.low_enc(
            queries,
            time_tokens + values,
            kv_mask=mask,
            q_coords=anchors,
            kv_coords=log_steps,
        )
        low = self.low_enc_ln(low if ema is None else low + ema)
        mid, raw_mid = self.mid_bank.encode(values, steps, mask=mask, y_scalar=scalar)
        high, raw_high = self.high_bank.encode(values, steps, mask=mask, y_scalar=scalar)
        return torch.cat((low, mid, high), dim=1), raw_mid, raw_high

    def _encode_covariates(self, past, y, mask, context, anchors, time_tokens):
        """Flatten channels into the batch for encoding, then restore (B, C, M, D)."""
        batch, channels = past.shape[:2]
        observed = torch.isfinite(past)
        binding = self.tgt_bind_enc(y)
        binding = binding * mask.unsqueeze(-1).to(binding.dtype)
        values = self.val_enc(torch.where(observed, past, 0.0)) + binding.unsqueeze(1) * observed + self.role_emb[1]
        z, _, _ = self._encode_channels(
            values.flatten(0, 1),
            observed[..., 0].flatten(0, 1),
            across_channels(context.steps, channels),
            across_channels(context.log_steps, channels),
            across_channels(anchors, channels),
            across_channels(time_tokens, channels),
        )
        z = z.unflatten(0, (batch, channels))
        valid = observed[..., 0].any(dim=2)
        # Missing channels are excluded as keys at every mixing layer.
        return z, valid

    def _decode(
        self,
        zt,
        y_asinh,
        mask,
        context,
        queries,
        query_time,
        anchors,
        ema_emb,
        raw_mid,
        raw_high,
    ):
        # Decode the three latent groups at each query time, then add the folded seasonal template.
        q_low = self.low_dec_ln(
            self.low_dec(
                query_time + self.role_emb[2],
                zt[:, : self.m_low],
                q_coords=queries.log_steps,
                kv_coords=anchors,
            )
            + ema_emb
        )
        q_mid, yw_mid = self.mid_bank.decode(zt[:, self.m_low : self.m_low + self.m_mid], raw_mid, queries.steps)
        q_high, yw_high = self.high_bank.decode(zt[:, self.m_low + self.m_mid :], raw_high, queries.steps)
        q = q_low + q_mid + q_high
        if yw_mid is not None and yw_high is not None:
            y_wave = (yw_mid + yw_high).clamp(-10.0, 10.0)
            q = q + self.wave_val_enc(y_wave.to(q.dtype))

        z_summary = zt.mean(dim=1)
        q_phase = self.phase_bank(
            y_asinh,
            context.steps,
            queries.steps,
            mask,
            self.high_bank.omega,
            raw_high,
            self.mid_bank.omega,
            raw_mid,
            z_summary,
        )
        return q + q_phase
