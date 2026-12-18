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
from .normalization import Standardizer
from .retrieval import CovariateRetrieval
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
    v4: str = "A"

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

        self.m_low = cfg.num_latents // 3
        self.m_spec = cfg.num_latents - self.m_low

        self.role_emb = nn.Parameter(torch.randn(3, d) * 0.2)

        self.low_dec = PreNormCrossBlock(d, cfg.nhead, cfg.d_ff, dropout=cfg.dropout, use_temporal_bias=True)
        self.low_dec_ln = nn.LayerNorm(d)
        self.bank = GatedCausalGaborBank(
            d,
            num_latents=self.m_spec,
            num_blocks=self.m_low,
            v4=cfg.v4,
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
        self.slope_gate = nn.Linear(d, 1)
        nn.init.zeros_(self.slope_gate.weight)
        nn.init.constant_(self.slope_gate.bias, -2.0)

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
        normalized, covars, scaler, slope_std = self._normalize(series, context, series_covar)
        x, observed = self._align(normalized, covars, queries.size(1))
        valid = observed.any(dim=-1)  # (B, K), one decision per channel
        steps = torch.cat((context, queries), dim=1) if x.size(2) > length else context

        values, last_target, t_last = self._embed(x, observed, steps, length)
        latents, anchors, state = self._encode(values, observed, steps, context, queries)
        latents = self._mix(latents, valid)  # (B, K, M, D)
        decoded = self._decode(latents, queries, anchors, state)  # (B, K, H, D)
        forecast = self._read(decoded, values, observed, valid, context, queries)
        logits = self.head(self.out_ln(forecast))
        offsets = ordered_quantiles(logits, self.quantile_anchor, self.gap_scale)
        preds_asinh = (last_target + offsets).float()

        with torch.amp.autocast(device_type=series.device.type, enabled=False):
            alpha = torch.sigmoid(self.slope_gate(latents[:, 0].mean(dim=1).float())).unsqueeze(-1)
            trend_lin = alpha * slope_std * (queries.float() - t_last)
            quantiles_lin = torch.sinh(preds_asinh.clamp(-10.0, 10.0)) + trend_lin
            if labels is not None:
                with torch.no_grad():
                    norm_labels = scaler.normalize(labels.float())
                if return_asinh:
                    return torch.asinh(quantiles_lin), torch.asinh(norm_labels)
                return quantiles_lin, norm_labels
            return scaler.denormalize(quantiles_lin)

    @staticmethod
    def _normalize(
        series: torch.Tensor,
        context: torch.Tensor,
        series_covar: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Standardizer, torch.Tensor]:
        """Standardize target history and covariates in FP32 and compute context OLS slope."""
        with torch.no_grad(), torch.amp.autocast(device_type=series.device.type, enabled=False):
            series_f = series.float()
            context_f = context.float()
            scaler = Standardizer.fit(series_f)
            normalized = scaler.normalize(series_f)
            valid = torch.isfinite(normalized)
            n = valid.sum(dim=1, keepdim=True).float()
            count = n.clamp_min(1.0)
            x_v = torch.where(valid, normalized, 0.0)
            t_v = torch.where(valid, context_f, 0.0)
            t_mean = t_v.sum(dim=1, keepdim=True) / count
            x_mean = x_v.sum(dim=1, keepdim=True) / count
            dt = torch.where(valid, t_v - t_mean, 0.0)
            dx = torch.where(valid, x_v - x_mean, 0.0)
            var_t = dt.square().sum(dim=1, keepdim=True) / count
            cov = (dt * dx).sum(dim=1, keepdim=True) / count
            slope_std = torch.where((var_t > 1e-12) & (n >= 2), cov / var_t.clamp_min(1e-12), 0.0)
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
        return normalized, covars, scaler, slope_std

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
        batch_idx = torch.arange(x.size(0), device=x.device)
        last_target = x[batch_idx, 0, last_index, :]
        t_last = steps[batch_idx, last_index, :].float()[:, None]
        return values, last_target[:, None], t_last

    def _encode(self, values, observed, steps, context, queries):
        """Compress each channel separately via a shared causal time-frequency Gabor grid."""
        batch, k, total, _ = values.shape
        length = context.size(1)
        has_future = total > length
        role = torch.cat((self.role_emb[:1], self.role_emb[1:2].expand(k - 1, -1)))
        role = role[None, :, None, :]
        tokens = (values + role).flatten(0, 1)
        seen = observed.flatten(0, 1)
        grid = across_channels(steps, k)
        query_grid = across_channels(queries, k)

        # Query rows may be interleaved or permuted. Only the chronological
        # history has neighbor-based integration weights.
        dt = self.bank._quadrature_dt(context)
        if has_future:
            dt = torch.cat((dt, torch.ones_like(steps[:, length:])), dim=1)
        weights = across_channels(dt, k) * seen.unsqueeze(-1)

        def encode(x, t, w, q):
            z_chunk, anc_chunk, (c_chunk, s_chunk) = self.bank(x, t, w, history_length=length, query_steps=q)
            return z_chunk, anc_chunk, c_chunk, s_chunk

        # Bound time-frequency grid memory by processing channel groups sequentially.
        chunk = 12
        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt or tokens.size(0) > chunk:
            parts = [
                checkpoint(encode, x, t, w, q, use_reentrant=False, preserve_rng_state=False)
                if use_ckpt
                else encode(x, t, w, q)
                for x, t, w, q in zip(
                    tokens.split(chunk), grid.split(chunk), weights.split(chunk), query_grid.split(chunk)
                )
            ]
            z, anchors, c_raw, s_raw = (torch.cat(rows) for rows in zip(*parts))
        else:
            z, anchors, c_raw, s_raw = encode(tokens, grid, weights, query_grid)
        return z.unflatten(0, (batch, k)), anchors, (c_raw, s_raw)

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

    def _decode(self, z, queries, anchors, state):
        """Reconstruct each channel at the H query times, summing temporal and harmonic reads."""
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
        q_spec = self.bank.decode(zt[:, self.m_low :], state, query_steps)
        return (q_low + q_spec).unflatten(0, (batch, k))

    def _read(self, decoded, values, observed, valid, context, queries):
        """Read covariates at each horizon and retrieve target history by covariate similarity."""
        length = context.size(1)
        mask = observed[:, 0, :length]
        # Zero inputs can still produce nonzero embeddings through learned biases.
        cov_observed = observed[:, 1:]
        cov = values[:, 1:].masked_fill(~cov_observed[..., None], 0)
        direct = cov[:, :, length:] if values.size(2) > length else 0
        q = self.horizon_read(decoded, valid, direct)
        target = values[:, 0, :length]
        by_covariates = self.retrieve(q, target, cov, cov_observed, mask)
        return q + by_covariates
