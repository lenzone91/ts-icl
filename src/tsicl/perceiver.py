"""Gabor ICL with a shared, immutable memory per forward pass."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .layers import DirectCovariateRetrieval, ICLBlock, ordered_quantiles
from .normalization import Standardizer, normalize_covariates
from .temporal import HarmonicDecoder, ScalarGabor, TimeGrid


@dataclass
class PerceiverConfig:
    """Shape, quantile and forecast limits of the Perceiver checkpoint."""

    d_model: int = 512
    nhead: int = 8
    d_ff: int = 1280
    num_latents: int = 128
    num_future_latents: int = 32
    num_latent_layers: int = 4
    dropout: float = 0.0
    start_quantile: float = 0.01
    end_quantile: float = 0.99
    nb_quantiles: int = 99
    max_context_length: int = 8192
    max_target_length: int = 720

    latent_checkpoint_threshold: int = 4096
    cell_dim: int = 64
    num_frequencies: int = 64
    memory_cycles: float = 4.0

    def __post_init__(self):
        if (
            min(
                self.num_latents,
                self.num_future_latents,
                self.num_latent_layers,
                self.d_model,
                self.nhead,
                self.cell_dim,
                self.d_ff,
            )
            < 1
        ):
            raise ValueError(
                "Model widths, heads, anchors and layers must be positive."
            )
        if self.d_model % self.nhead or self.cell_dim % self.nhead:
            raise ValueError("d_model and cell_dim must be divisible by nhead.")
        if (
            self.num_frequencies < 4
            or not math.isfinite(self.memory_cycles)
            or self.memory_cycles <= 0
        ):
            raise ValueError(
                "Expected at least four frequencies and a positive finite memory."
            )
        if (
            self.nb_quantiles < 1
            or not 0 <= self.start_quantile <= self.end_quantile <= 1
        ):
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

        m = cfg.cell_dim
        self.bank = ScalarGabor(cfg.num_frequencies, cfg.memory_cycles)
        self.raw = nn.Sequential(nn.Linear(1, m), nn.GELU(), nn.Linear(m, m))
        self.gabor = nn.Sequential(nn.Linear(3, m), nn.GELU(), nn.Linear(m, m))
        self.freq = nn.Linear(1, m)
        self.raw_type = nn.Parameter(torch.randn(m) * 0.02)
        self.signature = nn.Sequential(nn.Linear(m + 4, m), nn.GELU(), nn.Linear(m, m))
        self.role_scale = nn.Parameter(torch.ones(2, m))
        self.role_bias = nn.Parameter(torch.randn(2, m) * 0.02)
        self.kv = nn.Linear(m, 2 * m)
        # Distinct learned base embeddings for past anchors (0), future anchors (1), and queries (2).
        self.anchor_type = nn.Parameter(torch.randn(3, d) * 0.02)
        self.time = nn.Linear(2 + 2 * cfg.num_frequencies, d)
        self.blocks = nn.ModuleList(ICLBlock(cfg) for _ in range(cfg.num_latent_layers))
        self.harmonic = HarmonicDecoder(d, self.bank.periods, cfg.memory_cycles)
        self.retrieval = DirectCovariateRetrieval(d, m, cfg.nhead, cfg.dropout)
        self.out_ln = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, cfg.nb_quantiles),
        )
        nn.init.normal_(self.head[-1].weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias)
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
        context, queries = TimeGrid.from_coords(coords, future_coords)
        length = series.size(1)
        with torch.autocast(series.device.type, enabled=False):
            scaler = Standardizer.fit(series.float())
            target = scaler.normalize(series.float())
            cov = None
            if series_covar is not None and series_covar.size(1):
                cov = normalize_covariates(series_covar.float(), length)
            x, seen = self._align(target, cov, queries.size(1))
        history, future, valid, anchor_times, a_past, cutoff_spec, signature = self._memory(
            x, seen, context, queries
        )
        steps = torch.cat((anchor_times, queries), 1)
        # Shared time basis for all anchors (past + future) and queries.
        angle = steps * (2 * math.pi / self.bank.periods)
        features = torch.cat(
            (
                steps / 8192,
                steps.sign() * steps.abs().log1p() / 9,
                angle.cos(),
                angle.sin(),
            ),
            -1,
        )
        a_total = valid.size(1)
        a_fut = a_total - a_past
        h = queries.size(1)
        base = torch.cat(
            (
                self.anchor_type[0].expand(a_past, -1),
                self.anchor_type[1].expand(a_fut, -1),
                self.anchor_type[2].expand(h, -1),
            ),
            dim=0,
        )
        z = base + self.time(features)
        for block in self.blocks:
            if (
                self.training
                and torch.is_grad_enabled()
                and z.size(0) * z.size(1) >= self.cfg.latent_checkpoint_threshold
            ):
                z = checkpoint(block, z, history, future, valid, use_reentrant=False)
            else:
                z = block(z, history, future, valid)

        index = torch.arange(1, length + 1, device=x.device)
        last_idx = (seen[:, 0, :length] * index).amax(dim=-1).sub(1).clamp_min(0)
        last_target = x[
            torch.arange(x.size(0), device=x.device), 0, last_idx
        ].unsqueeze(1)
        harm_scalar, harm_feat = self.harmonic(
            self.out_ln(z[:, a_past - 1]), cutoff_spec[0], cutoff_spec[1], queries
        )
        z_fut = z[:, a_total:] + harm_feat
        if future is not None:
            z_fut = z_fut + self.retrieval(
                z[:, a_total:],
                x[:, 0, :length],
                seen[:, 0, :length],
                x[:, 1:],
                seen[:, 1:],
                signature[:, 1:],
            )
        logits = self.head(self.out_ln(z_fut))
        pred = (
            last_target.float()
            + harm_scalar
            + ordered_quantiles(logits, self.quantile_anchor, self.gap_scale)
        )
        if labels is not None:
            normalized = scaler.normalize(labels.float())
            if return_asinh:
                return pred, normalized.asinh()
            return pred.clamp(-10, 10).sinh(), normalized
        return scaler.denormalize(pred.clamp(-10, 10).sinh())

    def _cache(self, cells, mask):
        """Project once for all blocks. Keep history and raw-only queries compact."""
        b, n = cells.shape[:2]
        kv = self.kv(cells).view(
            b * n, -1, 2, self.cfg.nhead, self.cfg.cell_dim // self.cfg.nhead
        )
        key, value = kv.permute(2, 0, 3, 1, 4).unbind(0)
        return key, value, mask.reshape(b * n, -1)

    def _memory(self, x, seen, context, queries):
        """Embed past+future Gabor Laplace anchors, pool historical signatures, and cache K/V."""
        length = context.size(1)
        has_future = x.size(2) > length and queries.size(1) > 0
        edges_past = ScalarGabor._anchor_edges(length, self.cfg.num_latents, x.device)
        a_past = edges_past.numel() - 1
        if has_future:
            # Sort future queries chronologically so future anchors are invariant to query order.
            order = queries[..., 0].argsort(dim=1, stable=True)
            q_sorted = queries.gather(1, order.unsqueeze(-1))
            idx_k = order[:, None, :].expand(-1, x.size(1), -1)
            x_fut_sorted = x[:, :, length:].gather(2, idx_k.unsqueeze(-1))
            seen_fut_sorted = seen[:, :, length:].gather(2, idx_k)
            full_x = torch.cat((x[:, :, :length], x_fut_sorted), dim=2)
            full_seen = torch.cat((seen[:, :, :length], seen_fut_sorted), dim=2)
            full_time = torch.cat((context, q_sorted), dim=1)
            edges_fut = length + ScalarGabor._future_anchor_edges(
                queries.size(1), self.cfg.num_future_latents, x.device
            )
            edges = torch.cat((edges_past, edges_fut[1:]))
        else:
            full_x = x[:, :, :length]
            full_seen = seen[:, :, :length]
            full_time = context
            edges = edges_past

        moments, valid, ends = self.bank(
            full_x[..., 0],
            full_seen,
            full_time,
            self.cfg.num_latents,
            bidirectional=True,
            edges=edges,
        )
        spec = self.gabor(moments) + self.freq(self.bank.periods.log()[:, None] / 8)
        raw = self.raw(full_x[:, :, ends].transpose(1, 2)) + self.raw_type
        cells = torch.cat((raw.unsqueeze(3), spec), 3)
        mask = torch.cat(
            (full_seen[:, :, ends].transpose(1, 2).unsqueeze(3), valid), 3
        )
        if has_future:
            # Future anchors only carry channels actually observed in the future (never the target).
            has_fut_obs = seen[:, :, length:].any(dim=2)
            mask = torch.cat(
                (mask[:, :a_past], mask[:, a_past:] & has_fut_obs[:, None, :, None]),
                dim=1,
            )
        # Pool only observed historical cells, separately for every sample and channel,
        # and enrich with causal target-channel correlations (lags 0, 1, 24) + obs fraction.
        hist_cells = cells[:, :a_past]
        hist_mask = mask[:, :a_past]
        total = hist_cells.masked_fill(~hist_mask[..., None], 0).sum(
            (1, 3), dtype=torch.float32
        )
        pooled = total / hist_mask.sum((1, 3)).clamp_min(1)[..., None]
        corr_stats = self._channel_stats(x[:, :, :length, 0], seen[:, :, :length])
        signature = self.signature(torch.cat((pooled.to(cells.dtype), corr_stats.to(cells.dtype)), dim=-1))
        role = torch.arange(x.size(1), device=x.device).clamp_max(1)
        scale = self.role_scale[role]
        bias = self.role_bias[role] + signature
        cells = cells * scale[:, None, :] + bias[:, None, :, None, :]
        # Project anchor K/V once, then split target (past anchors) and covariates (all anchors).
        b, a_total, k_ch, f_ch = cells.shape[:4]
        kv = self.kv(cells).view(
            b, a_total, k_ch, f_ch, 2, self.cfg.nhead, self.cfg.cell_dim // self.cfg.nhead
        )
        tgt_kv = kv[:, :a_past, :1].reshape(b * a_past, f_ch, 2, self.cfg.nhead, -1)
        tgt_k, tgt_v = tgt_kv.permute(2, 0, 3, 1, 4).unbind(0)
        target_cache = (tgt_k, tgt_v, mask[:, :a_past, :1].reshape(b * a_past, -1))
        cov_cache = None
        if k_ch > 1:
            cov_kv = kv[:, :, 1:].reshape(
                b * a_total, (k_ch - 1) * f_ch, 2, self.cfg.nhead, -1
            )
            cov_k, cov_v = cov_kv.permute(2, 0, 3, 1, 4).unbind(0)
            cov_cache = (cov_k, cov_v, mask[:, :, 1:].reshape(b * a_total, -1))
        history = (target_cache, cov_cache)
        future = None
        if has_future:
            # Unknown target never enters the future query cache. Each query sees its exact covariates.
            values = x[:, 1:, length:].transpose(1, 2)
            tokens = (self.raw(values) + self.raw_type) * scale[1:] + bias[:, None, 1:]
            future = self._cache(tokens, seen[:, 1:, length:].transpose(1, 2))
        cutoff_spec = (moments[:, a_past - 1, 0], valid[:, a_past - 1, 0])
        return (
            history,
            future,
            mask.any((2, 3)),
            full_time[:, ends],
            a_past,
            cutoff_spec,
            signature,
        )

    @staticmethod
    def _channel_stats(x_hist: torch.Tensor, seen_hist: torch.Tensor) -> torch.Tensor:
        """Compute causal target-to-channel correlations at lags (0, 1, 24) and observed fraction."""
        with torch.autocast(x_hist.device.type, enabled=False):
            xf = x_hist.float()
            t = xf.size(2)
            y = xf[:, :1]  # (B, 1, T)
            sy = seen_hist[:, :1]
            corrs = []
            for lag in (0, 1, 24):
                if t > lag:
                    y_s = y[:, :, lag:]
                    x_s = xf[:, :, : t - lag]
                    both = (sy[:, :, lag:] & seen_hist[:, :, : t - lag]).float()
                    n = both.sum(dim=2, keepdim=True).clamp_min(1.0)
                    ym = (y_s * both).sum(dim=2, keepdim=True) / n
                    xm = (x_s * both).sum(dim=2, keepdim=True) / n
                    dy = (y_s - ym) * both
                    dx = (x_s - xm) * both
                    num = (dy * dx).sum(dim=2)
                    den = (dy.square().sum(dim=2) * dx.square().sum(dim=2)).sqrt()
                    corr = torch.where(den > 1e-6, num / den.clamp_min(1e-6), 0.0)
                else:
                    corr = xf.new_zeros(xf.shape[:2])
                corrs.append(corr.clamp(-1.0, 1.0))
            obs_frac = seen_hist.float().mean(dim=2)
            return torch.stack((*corrs, obs_frac), dim=-1)

    @staticmethod
    def _align(series, series_covar, horizon):
        """Place the target first and keep a separate observation mask for every channel."""
        length = series.size(1)
        # Only the target history enters the model. Query labels are never inputs.
        channels = series.unsqueeze(1)
        if series_covar is not None and series_covar.size(1):
            total = series_covar.size(2)
            if total not in (length, length + horizon):
                raise ValueError(
                    "Covariates must cover history or history plus horizon."
                )
            if total > length:
                channels = nn.functional.pad(
                    channels, (0, 0, 0, horizon), value=torch.nan
                )
            channels = torch.cat((channels, series_covar), dim=1)

        observed = torch.isfinite(channels[..., 0])
        x = torch.asinh(channels.masked_fill(~observed.unsqueeze(-1), 0))
        return x, observed
