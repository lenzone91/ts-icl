"""Perceiver forecaster for continuous time series."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .covariates import ChannelBlock, HorizonRead
from .layers import (
    FeedForward,
    RMSNorm,
    TemporalLatentDecoder,
    ordered_quantiles,
)
from .normalization import LinearDetrender, Standardizer
from .retrieval import (
    CovariateRetrieval,
    FourierInnovationRidge,
    PeriodicRetrieval,
    fused_target_read,
)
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
    experiment: str = "N18Ridge"
    ridge_windows: tuple[int, ...] = (32, 256, 2048)

    def __post_init__(self):
        if self.num_latents < 12 or self.num_latent_layers < 1:
            raise ValueError("Expected at least 12 latents and one processing block.")
        if self.num_latents % 3 != 0:
            raise ValueError("num_latents must be divisible by 3.")
        if (
            self.nb_quantiles < 1
            or not 0 <= self.start_quantile <= self.end_quantile <= 1
        ):
            raise ValueError("Expected a nonempty quantile grid in [0, 1].")
        if self.nb_quantiles > 1 and self.start_quantile == self.end_quantile:
            raise ValueError("Multiple quantiles require distinct endpoints.")
        n = self.latent_checkpoint_threshold
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("Checkpoint threshold must be a nonnegative integer.")
        self.ridge_windows = tuple(int(w) for w in self.ridge_windows)
        if not self.ridge_windows or any(w < 1 for w in self.ridge_windows):
            raise ValueError(
                "ridge_windows must be a non-empty sequence of positive integers."
            )


class Perceiver(nn.Module):
    """Forecast quantiles from temporal and spectral latents and aligned covariates."""

    def __init__(self, cfg: PerceiverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.m_time = cfg.num_latents // 3
        self.m_spec = cfg.num_latents - self.m_time

        self.time_dec = TemporalLatentDecoder(d, cfg.nhead, dropout=cfg.dropout)
        self.time_dec_ln = RMSNorm(d)
        self.bank = GatedCausalGaborBank(
            d,
            num_latents=self.m_spec,
            num_blocks=self.m_time,
        )
        d_tok = self.bank.d_val
        self.role_emb = nn.Parameter(torch.randn(2, d) * 0.2)
        self.horizon_read = HorizonRead(d, cfg.nhead, cfg.dropout)
        self.lat_blocks = nn.ModuleList(
            ChannelBlock(
                d,
                cfg.nhead,
                cfg.d_ff,
                cfg.dropout,
                mix_channels=((cfg.num_latent_layers - 1 - i) % 2 == 0),
            )
            for i in range(cfg.num_latent_layers)
        )
        self.lat_ln = RMSNorm(d)

        # Apply the horizon FFN once after HorizonRead collapses K -> 1.
        self.post_ff_norm = RMSNorm(d)
        self.post_ff = FeedForward(d, cfg.d_ff, dropout=cfg.dropout)

        self.out_ln = RMSNorm(d)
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

        self.joint = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, d_tok))
        self.direct_proj = nn.Linear(d_tok, d, bias=False)
        self.retrieve = CovariateRetrieval(d, d_tok)
        self.periodic_read = PeriodicRetrieval(d, d_tok)
        self.innovation_ridge = FourierInnovationRidge(d, windows=cfg.ridge_windows)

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
        normalized, covars, detrender, scaler = self._normalize(
            series, context, series_covar, queries
        )
        x, observed = self._align(normalized, covars, queries.size(1))
        valid = observed.any(dim=-1)  # (B, K), one decision per channel
        has_cov = valid[:, 1:].any(dim=1)
        steps = self._join_steps(context, queries) if x.size(2) > length else context

        values, last_target = self._embed(x, observed, length)
        latents, anchors, state, anchor_mask = self._encode(
            values, observed, steps, context, queries
        )
        # Assign target/covariate roles after the shared Gabor analysis.
        k = latents.size(1)
        if k == 1:
            latents = latents + self.role_emb[:1].to(latents.dtype)[None, :, None, :]
        else:
            role = torch.cat((self.role_emb[:1], self.role_emb[1:].expand(k - 1, -1)))
            latents = latents + role.to(latents.dtype)[None, :, None, :]
        latents = self._mix(latents, valid, has_cov)  # (B, K, M, D)
        decoded = self._decode(latents, queries, anchors, state, anchor_mask)  # (B, K, H, D)
        forecast = self._read(
            decoded,
            values,
            observed,
            valid,
            has_cov,
            context,
            queries,
            cov_latents=latents[:, 1:].mean(dim=2) if k > 1 else None,
        )
        ridge_feat = self.innovation_ridge(x, observed, context, queries)
        if ridge_feat is not None:
            forecast = forecast + ridge_feat
        forecast = forecast + self.post_ff(self.post_ff_norm(forecast))
        logits = self.head(self.out_ln(forecast))
        preds_asinh = ordered_quantiles(
            logits, self.quantile_anchor, self.gap_scale, offset=last_target
        )

        with torch.amp.autocast(device_type=series.device.type, enabled=False):
            if labels is not None:
                with torch.no_grad():
                    norm_labels = scaler.normalize(
                        detrender.transform(labels.float(), queries.float())
                    )
                if return_asinh:
                    return preds_asinh, torch.asinh(norm_labels)
                return torch.sinh(preds_asinh.clamp(-10.0, 10.0)), norm_labels
            quantiles = torch.sinh(preds_asinh.clamp(-10.0, 10.0))
            return detrender.inv_transform(
                scaler.denormalize(quantiles), queries.float()
            )

    @staticmethod
    def _normalize(
        series: torch.Tensor,
        context: torch.Tensor,
        series_covar: torch.Tensor | None,
        queries: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, LinearDetrender, Standardizer]:
        """Detrend and standardize target history and covariates in FP32."""
        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=series.device.type, enabled=False),
        ):
            series_f = series.float()
            context_f = context.float()
            detrender = LinearDetrender()
            normalized, scaler = detrender.fit_and_standardize(series_f, context_f)
            covars = None
            if series_covar is not None and series_covar.size(1):
                covars = series_covar.float()
                b, c, total, _ = covars.shape
                length = series.size(1)
                # When the target is linearly detrended, also detrend strongly trended
                # covariates using history-only OLS so trended pairs stay aligned.
                cov_det = LinearDetrender()
                ctx_bc = context_f[:, None].expand(b, c, length, 1).reshape(b * c, length, 1)
                cov_det.fit(covars[:, :, :length].reshape(b * c, length, 1), ctx_bc)
                gate = detrender.applied.expand(b, c, 1).reshape(b * c, 1, 1)
                cov_det.slope = torch.where(gate, cov_det.slope, 0.0)
                if total > length:
                    if queries is not None:
                        q_f = queries.float()
                    else:
                        q_f = (
                            context_f[:, -1:]
                            + torch.arange(
                                1, total - length + 1, device=covars.device, dtype=torch.float32
                            ).view(1, -1, 1)
                        )
                    steps_f = torch.cat((context_f, q_f), dim=1)
                    steps_bc = steps_f[:, None].expand(b, c, total, 1).reshape(b * c, total, 1)
                else:
                    steps_bc = ctx_bc
                covars = cov_det.transform(covars.reshape(b * c, total, 1), steps_bc).view(
                    b, c, total, 1
                )
                # Future scenarios must never change historical keys, even through scaling.
                history = covars[:, :, :length]
                stats, has_past, _ = Standardizer.fit_with_stats(
                    history, dim=2, eps=1e-7
                )
                if total > length:
                    # Centering a single observation or a constant scenario would erase its level.
                    future, _, varies = Standardizer.fit_with_stats(
                        covars[:, :, length:], dim=2, eps=1e-7
                    )
                    use_future = ~has_past & varies
                    stats = Standardizer(
                        torch.where(use_future, future.mean, stats.mean),
                        torch.where(use_future, future.std, stats.std),
                    )
                covars = stats.normalize(covars)
        return normalized, covars, detrender, scaler

    @staticmethod
    def _join_steps(context: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """Concatenate history and query coordinates while preserving stride(0) == 0."""
        batch = context.size(0)
        if batch > 1 and context.stride(0) == 0 and queries.stride(0) == 0:
            return torch.cat((context[:1], queries[:1]), dim=1).expand(batch, -1, -1)
        return torch.cat((context, queries), dim=1)

    @staticmethod
    def _align(
        series: torch.Tensor, series_covar: torch.Tensor | None, horizon: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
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

    def _embed(
        self, x: torch.Tensor, observed: torch.Tensor, length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed scalar values and retain the last observed target."""
        values = self.joint(x)
        index = torch.arange(1, length + 1, device=x.device)
        last_index = (observed[:, 0, :length] * index).amax(dim=-1).sub(1).clamp_min(0)
        last_target = x[torch.arange(x.size(0), device=x.device), 0, last_index, :]
        return values, last_target[:, None]

    def _encode(
        self,
        values: torch.Tensor,
        observed: torch.Tensor,
        steps: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Compress each channel separately via a shared causal time-frequency Gabor grid."""
        batch, k, total, _ = values.shape
        length = context.size(1)
        has_future = total > length
        tokens = values.flatten(0, 1)
        seen = observed.flatten(0, 1)

        # Query rows may be interleaved or permuted. Only the chronological
        # history has neighbor-based per-channel integration weights.
        hist_weights = self.bank._per_channel_quadrature_dt(context, seen[:, :length])
        if has_future:
            fut_weights = seen[:, length:].unsqueeze(-1).to(hist_weights.dtype)
            weights = torch.cat((hist_weights, fut_weights), dim=1)
        else:
            weights = hist_weights

        def encode(x, t, w, q):
            z_chunk, anc_chunk, (c_chunk, s_chunk), mask_chunk = self.bank(
                x, t, w, history_length=length, query_steps=q, return_mask=True
            )
            return z_chunk, anc_chunk, c_chunk, s_chunk, mask_chunk

        # Bound sequence (B*K*T) and grid (B*K*n_hist*M) memory along batch so K channels
        # keep sharing time kernels. Inference needs no saved activations, so use larger chunks.
        grad_on = torch.is_grad_enabled()
        channel_cap = 48 if grad_on else 128
        token_cap = 131_072 if grad_on else 524_288
        total_tokens = batch * k * total
        batch_chunk = max(
            1, min(channel_cap // max(k, 1), token_cap // max(k * total, 1))
        )
        use_ckpt = (
            self.training and grad_on and (batch * k >= 32 or total_tokens >= 65_536)
        )

        def run_chunk(x, t, w, q):
            if use_ckpt:
                return checkpoint(
                    encode, x, t, w, q, use_reentrant=False, preserve_rng_state=False
                )
            return encode(x, t, w, q)

        if batch <= batch_chunk:
            z, anchors, c_raw, s_raw, anchor_mask = run_chunk(tokens, steps, weights, queries)
        else:
            parts = [
                run_chunk(
                    tokens[start * k : stop * k],
                    steps[start:stop],
                    weights[start * k : stop * k],
                    queries[start:stop],
                )
                for start in range(0, batch, batch_chunk)
                for stop in (min(batch, start + batch_chunk),)
            ]
            z, anchors, c_raw, s_raw, anchor_mask = (torch.cat(rows) for rows in zip(*parts))
        return z.unflatten(0, (batch, k)), anchors, (c_raw, s_raw), anchor_mask

    def _mix(
        self, z: torch.Tensor, valid: torch.Tensor, has_cov: torch.Tensor
    ) -> torch.Tensor:
        """Alternate attention across channels and across latent positions."""
        batch, k = z.shape[:2]
        checkpoint_blocks = (
            self.training
            and torch.is_grad_enabled()
            and batch * k * self.cfg.num_latents >= self.cfg.latent_checkpoint_threshold
        )
        for block in self.lat_blocks:
            if checkpoint_blocks:
                z = checkpoint(block, z, valid, has_cov, use_reentrant=False)
            else:
                z = block(z, valid, has_cov)
        return z

    def _decode(
        self,
        z: torch.Tensor,
        queries: torch.Tensor,
        anchors: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        anchor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruct each channel at the H query times, summing temporal and harmonic reads."""
        batch, k = z.shape[:2]
        zt = self.lat_ln(z.flatten(0, 1))
        q_time = self.time_dec_ln(
            self.time_dec(zt[:, : self.m_time], queries, anchors, kv_mask=anchor_mask)
        )
        q_spec = self.bank.decode(zt[:, self.m_time :], state, queries)
        return (q_time + q_spec).unflatten(0, (batch, k))

    def _read(
        self,
        decoded: torch.Tensor,
        values: torch.Tensor,
        observed: torch.Tensor,
        valid: torch.Tensor,
        has_cov: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
        *,
        cov_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Read covariates at each horizon and retrieve two views of target history."""
        length = context.size(1)
        mask = observed[:, 0, :length]
        cov_observed = observed[:, 1:]
        cov_raw = values[:, 1:]
        # Only mask the future slice needed by direct_proj; history is pooled with cov_observed.
        if values.size(2) > length and cov_raw.size(1) > 0:
            cov_fut = cov_raw[:, :, length:].masked_fill(
                ~cov_observed[:, :, length:, None], 0
            )
            direct = self.direct_proj(cov_fut)
        else:
            direct = 0
        q = self.horizon_read(decoded, valid, direct, has_cov=has_cov)
        target = values[:, 0, :length]
        retrieved = fused_target_read(
            self.retrieve,
            self.periodic_read,
            q,
            target,
            cov_raw,
            cov_observed,
            context,
            queries,
            mask,
            cov_latents=cov_latents,
        )
        return q + retrieved
