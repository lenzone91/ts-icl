"""Perceiver forecaster for continuous time series."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .covariates import ChannelBlock, HorizonRead
from .layers import (
    PreNormCrossBlock,
    across_channels,
    ordered_quantiles,
)
from .normalization import LinearDetrender, Standardizer
from .retrieval import CovariateRetrieval, PeriodicRetrieval
from .temporal import GatedCausalGaborBank, TimeGrid


@dataclass
class PerceiverConfig:
    """Shape, quantile and forecast limits of the Perceiver checkpoint."""

    d_model: int = 512
    nhead: int = 8
    d_ff: int = 1280
    num_latents: int = 96
    num_latent_layers: int = 4
    dropout: float = 0.0
    start_quantile: float = 0.01
    end_quantile: float = 0.99
    nb_quantiles: int = 99
    max_context_length: int = 8192
    max_target_length: int = 720

    latent_checkpoint_threshold: int = 4096

    def __post_init__(self):
        if self.num_latents < 12 or self.num_latent_layers < 1:
            raise ValueError("Expected at least 12 latents and one processing block.")
        if self.num_latents % 3 != 0:
            raise ValueError("num_latents must be divisible by 3.")
        if self.nb_quantiles < 1 or not 0 <= self.start_quantile <= self.end_quantile <= 1:
            raise ValueError("Expected a nonempty quantile grid in [0, 1].")
        if self.nb_quantiles > 1 and self.start_quantile == self.end_quantile:
            raise ValueError("Multiple quantiles require distinct endpoints.")
        n = self.latent_checkpoint_threshold
        if type(n) is not int or n < 0:
            raise ValueError("Checkpoint threshold must be a nonnegative integer.")


class Perceiver(nn.Module):
    """Forecast quantiles from temporal and spectral latents and aligned covariates."""

    def __init__(self, cfg: PerceiverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.m_low = self.m_mid = self.m_high = cfg.num_latents // 3

        self.role_emb = nn.Parameter(torch.randn(3, d) * 0.2)

        self.low_latents = nn.Parameter(torch.randn(1, self.m_low, d) * 0.05)
        anchors = torch.linspace(0.0, 1.0, self.m_low, dtype=torch.float32).view(1, self.m_low, 1)
        self.register_buffer("low_anchors", anchors, persistent=False)
        self.low_enc = PreNormCrossBlock(d, cfg.nhead, cfg.d_ff, dropout=cfg.dropout, use_temporal_bias=True)
        self.low_enc_ln = nn.LayerNorm(d)
        self.low_dec = PreNormCrossBlock(d, cfg.nhead, cfg.d_ff, dropout=cfg.dropout, use_temporal_bias=True)
        self.low_dec_ln = nn.LayerNorm(d)
        # MID and HIGH share a boundary at 36 steps.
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
        self.horizon_read = HorizonRead(d, cfg.nhead, cfg.dropout)
        self.lat_blocks = nn.ModuleList(
            ChannelBlock(d, cfg.nhead, cfg.d_ff, cfg.dropout) for _ in range(cfg.num_latent_layers)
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

        self.joint = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, d))
        self.retrieve = CovariateRetrieval(d)
        self.periodic_read = PeriodicRetrieval(d)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        future_coords: torch.Tensor,
        *,
        series_covar: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_asinh: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forecast (B, H, Q) quantiles from raw target history and optional covariates.

        T is the history length, H the horizon, K the number of channels
        including the target, M the latent count and D the embedding width.
        When `labels` is supplied, returns `(predictions, transformed_labels)`
        in normalized space (`asinh` when `return_asinh=True`) for training.
        """
        length = series.size(1)
        context, queries = TimeGrid.from_coords(coords, future_coords)
        normalized, covars, detrender, scaler = self._normalize(series, context, series_covar)
        x, observed = self._align(normalized, covars, queries.size(1))
        valid = observed.any(dim=-1)  # (B, K), one decision per channel
        steps = torch.cat((context, queries), dim=1) if x.size(2) > length else context

        values, last_target = self._embed(x, observed, steps, length)
        latents, anchors, mid, high = self._encode(values, observed, steps, context)
        latents = self._mix(latents, valid)  # (B, K, M, D)
        decoded = self._decode(latents, queries, anchors, mid, high)  # (B, K, H, D)
        forecast = self._read(decoded, values, observed, valid, context, queries)
        logits = self.head(self.out_ln(forecast))
        offsets = ordered_quantiles(logits, self.quantile_anchor, self.gap_scale)
        preds_asinh = (last_target + offsets).float()

        with torch.amp.autocast(device_type=series.device.type, enabled=False):
            if labels is not None:
                with torch.no_grad():
                    norm_labels = scaler.normalize(detrender.transform(labels.float(), queries.float()))
                if return_asinh:
                    return preds_asinh, torch.asinh(norm_labels)
                return torch.sinh(preds_asinh.clamp(-10.0, 10.0)), norm_labels
            quantiles = torch.sinh(preds_asinh.clamp(-10.0, 10.0))
            return detrender.inv_transform(scaler.denormalize(quantiles), queries.float())

    @staticmethod
    def _normalize(
        series: torch.Tensor,
        context: torch.Tensor,
        series_covar: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, LinearDetrender, Standardizer]:
        """Detrend and standardize target history and covariates in FP32."""
        with torch.no_grad(), torch.amp.autocast(device_type=series.device.type, enabled=False):
            series_f = series.float()
            context_f = context.float()
            detrender = LinearDetrender()
            detrender.fit(series_f, context_f)
            detrended = detrender.transform(series_f, context_f)
            scaler = Standardizer.fit(detrended)
            normalized = scaler.normalize(detrended)
            covars = None
            if series_covar is not None and series_covar.size(1):
                covars = series_covar.float()
                length = series.size(1)
                # Future scenarios must never change historical keys, even through scaling.
                history = covars[:, :, :length]
                stats = Standardizer.fit(history, dim=2, eps=1e-7)
                if covars.size(2) > length:
                    has_past = torch.isfinite(history).any(dim=2, keepdim=True)
                    scenario = covars[:, :, length:]
                    future = Standardizer.fit(scenario, dim=2, eps=1e-7)
                    # Centering a single observation or a constant scenario would erase its level.
                    low = scenario.nan_to_num(nan=torch.inf).amin(dim=2, keepdim=True)
                    high = scenario.nan_to_num(nan=-torch.inf).amax(dim=2, keepdim=True)
                    varies = high > low
                    use_future = ~has_past & varies
                    stats = Standardizer(
                        torch.where(use_future, future.mean, stats.mean),
                        torch.where(use_future, future.std, stats.std),
                    )
                covars = stats.normalize(covars)
        return normalized, covars, detrender, scaler

    @staticmethod
    def _align(series, series_covar, horizon):
        """Place the target first and keep a separate observation mask for every channel."""
        length = series.size(1)
        # Only the target history enters the model. Query labels are never inputs.
        channels = series.unsqueeze(1)
        if series_covar is not None and series_covar.size(1):
            total = series_covar.size(2)
            if total not in (length, length + horizon):
                raise ValueError("Covariates must cover history or history plus horizon.")
            if total > length:
                channels = nn.functional.pad(channels, (0, 0, 0, horizon), value=torch.nan)
            channels = torch.cat((channels, series_covar), dim=1)

        observed = torch.isfinite(channels[..., 0])
        x = torch.asinh(channels.masked_fill(~observed.unsqueeze(-1), 0))
        return x, observed

    def _embed(self, x, observed, steps, length):
        """Combine value and relative time. Retain the last observed target."""
        features = torch.cat((x, (steps[:, None] / 8192).expand_as(x)), -1)
        values = self.joint(features)
        index = torch.arange(1, length + 1, device=x.device)
        last_index = (observed[:, 0, :length] * index).amax(dim=-1).sub(1).clamp_min(0)
        last_target = x[torch.arange(x.size(0), device=x.device), 0, last_index, :]
        return values, last_target[:, None]

    def _encode(self, values, observed, steps, context):
        """Compress each channel separately. The three banks share the same observations."""
        batch, k, total, _ = values.shape
        length = context.size(1)
        has_future = total > length
        role = torch.cat((self.role_emb[:1], self.role_emb[1:2].expand(k - 1, -1)))
        role = role[None, :, None, :]
        tokens = (values + role).flatten(0, 1)
        seen = observed.flatten(0, 1)
        grid = across_channels(steps, k)
        # Always span the history, even for an empty channel. A collapsed
        # grid makes the Gaussian decoder bias ill-conditioned in BF16.
        low_grid = grid
        if has_future:
            low_grid = torch.cat(
                (
                    grid[:, :length],
                    grid[:, length:].masked_fill(~seen[:, length:, None], 0),
                ),
                dim=1,
            )
        start = low_grid.amin(dim=1, keepdim=True)
        end = low_grid.amax(dim=1, keepdim=True)
        anchors = start + self.low_anchors * (end - start).clamp_min(0.1)
        low_queries = (self.low_latents + role).expand(batch, -1, -1, -1).flatten(0, 1)
        low = self.low_enc(
            low_queries,
            tokens,
            kv_mask=seen,
            q_coords=anchors,
            kv_coords=low_grid,
        )
        low = self.low_enc_ln(low)

        # Query rows may be interleaved or permuted. Only the chronological
        # history has neighbor-based integration weights.
        dt = self.mid_bank._quadrature_dt(context)
        if has_future:
            dt = torch.cat((dt, torch.ones_like(steps[:, length:])), dim=1)
        weights = across_channels(dt, k) * seen.unsqueeze(-1)
        mid, raw_mid = self.mid_bank.encode(tokens, grid, weights)
        high, raw_high = self.high_bank.encode(tokens, grid, weights)
        z = torch.cat((low, mid, high), dim=1).unflatten(0, (batch, k))
        return z, anchors, raw_mid, raw_high

    def _mix(self, z, valid):
        """Alternate attention across channels and across latent positions."""
        batch, k = z.shape[:2]
        checkpoint_blocks = (
            self.training
            and torch.is_grad_enabled()
            and batch * k * self.cfg.num_latents >= self.cfg.latent_checkpoint_threshold
        )
        for block in self.lat_blocks:
            if checkpoint_blocks:
                z = checkpoint(block, z, valid, use_reentrant=False)
            else:
                z = block(z, valid)
        return z

    def _decode(self, z, queries, anchors, raw_mid, raw_high):
        """Reconstruct each channel at the H query times, summing LOW, MID and HIGH."""
        batch, k = z.shape[:2]
        zt = self.lat_ln(z.flatten(0, 1))
        query_steps = across_channels(queries, k)
        query = self.role_emb[2].expand(*query_steps.shape[:2], -1)
        q_low = self.low_dec_ln(
            self.low_dec(
                query,
                zt[:, : self.m_low],
                q_coords=query_steps,
                kv_coords=anchors,
            )
        )
        q_mid = self.mid_bank.decode(zt[:, self.m_low : self.m_low + self.m_mid], raw_mid, query_steps)
        q_high = self.high_bank.decode(zt[:, self.m_low + self.m_mid :], raw_high, query_steps)
        return (q_low + q_mid + q_high).unflatten(0, (batch, k))

    def _read(self, decoded, values, observed, valid, context, queries):
        """Read covariates at each horizon and retrieve two views of target history."""
        length = context.size(1)
        mask = observed[:, 0, :length]
        # Zero inputs can still produce nonzero embeddings through learned biases.
        cov_observed = observed[:, 1:]
        cov = values[:, 1:].masked_fill(~cov_observed[..., None], 0)
        direct = cov[:, :, length:] if values.size(2) > length else 0
        q = self.horizon_read(decoded, valid, direct)
        target = values[:, 0, :length]
        by_covariates = self.retrieve(q, target, cov, cov_observed, mask)
        by_period = self.periodic_read(target, context, queries, mask)
        return q + (by_covariates + by_period)
