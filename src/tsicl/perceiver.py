"""Perceiver forecaster for continuous time series."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .chronos_patch import PatchedTimeGroupBackbone, PatchGroupEncoder
from .covariates import ChannelBlock, HorizonRead
from .lag_memory import LagMemory
from .n26 import CovariateMemory, CrossChannelMixer
from .layers import (
    FeedForward,
    RMSNorm,
    TemporalLatentDecoder,
    ordered_quantiles,
)
from .moments import GaborMoments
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
    # Stored as a list so dataclass asdict() matches JSON/primitive checkpoint serialization on resume.
    ridge_windows: list[int] = field(default_factory=lambda: [32, 256, 2048])

    channelwise_detrend: bool = False
    detrend_threshold: float = 0.5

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
        self.ridge_windows = [int(w) for w in self.ridge_windows]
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

        self.is_chronos = cfg.experiment in (
            "Chronos3Mini",
            "Chronos3MiniLag",
            "Chronos3MiniP8",
            "Chronos3MiniP8Lag",
            "Chronos3MiniP8_8L",
        )
        if self.is_chronos:
            p_size = (
                8
                if cfg.experiment
                in ("Chronos3MiniP8", "Chronos3MiniP8Lag", "Chronos3MiniP8_8L")
                else 16
            )
            n_layers = 8 if cfg.experiment == "Chronos3MiniP8_8L" else 6
            self.chronos = PatchedTimeGroupBackbone(
                d_model=d,
                nhead=cfg.nhead,
                d_ff=1536,
                num_layers=n_layers,
                patch_size=p_size,
                d_sub=128,
                out_dim=d,
                dropout=cfg.dropout,
            )
            self.uses_memory = cfg.experiment in ("Chronos3MiniLag", "Chronos3MiniP8Lag")
            if self.uses_memory:
                d_tok = 64
                self.joint = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, d_tok))
                self.memory = LagMemory(
                    d_tok,
                    d,
                    multi_lag=(cfg.experiment == "Chronos3MiniP8Lag"),
                )
            self.static_enc = nn.Sequential(
                nn.Linear(1, 64),
                nn.GELU(),
                nn.Linear(64, 64),
            )
            self.static_proj = nn.Linear(128, d, bias=False)
            nn.init.normal_(self.static_proj.weight, std=0.01)
            self.out_ln = RMSNorm(d)
            self.head = nn.Sequential(
                nn.Linear(d, d * 2),
                nn.GELU(),
                nn.Linear(d * 2, cfg.nb_quantiles),
            )
            self.anchor_gate = nn.Linear(d, 1)
            nn.init.zeros_(self.anchor_gate.weight)
            with torch.no_grad():
                self.anchor_gate.bias.fill_(2.0)
            return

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
        # Horizon-conditioned gate on the `last_target` anchor offset (high persistence prior at init).
        self.anchor_gate = nn.Linear(d, 1)
        nn.init.zeros_(self.anchor_gate.weight)
        with torch.no_grad():
            self.anchor_gate.bias.fill_(2.0)

        self.fused = cfg.experiment in (
            "N24Linear",
            "N25Memory",
            "N26FullRange",
            "N26CrossMix",
            "N26CovMatch",
            "N26Combined",
            "N27MultiLag",
            "N27SpikeHead",
            "N27Cov4Head",
            "N28PatchCov",
            "N29PatchGabor",
            "N29PatchGaborCov",
            "N30DualPure",
            "N30DualCov",
        )
        self.uses_cross_mix = cfg.experiment in ("N26CrossMix", "N26Combined")
        self.uses_cov_match = cfg.experiment in (
            "N26CovMatch",
            "N27MultiLag",
            "N27SpikeHead",
            "N27Cov4Head",
            "N28PatchCov",
            "N29PatchGaborCov",
            "N30DualCov",
        )
        self.uses_patch_cov = cfg.experiment == "N28PatchCov"
        self.uses_dual_patch = cfg.experiment in ("N30DualPure", "N30DualCov")
        self.uses_patch_gabor = cfg.experiment in ("N29PatchGabor", "N29PatchGaborCov")
        self.uses_memory = cfg.experiment in (
            "N25Memory",
            "N26FullRange",
            "N26CrossMix",
            "N26CovMatch",
            "N26Combined",
            "N27MultiLag",
            "N27SpikeHead",
            "N27Cov4Head",
            "N28PatchCov",
            "N29PatchGabor",
            "N29PatchGaborCov",
            "N30DualPure",
            "N30DualCov",
        )
        self.full_range_memory = cfg.experiment in ("N26FullRange", "N26Combined")
        self.uses_moments = self.fused or cfg.experiment in ("N21Moment", "N22AC")
        if not self.uses_moments:
            # High-resolution cutoff summary (6 scalars) + global target context summary (8 scalars).
            self.context_proj = nn.Sequential(
                nn.Linear(14, 64),
                nn.GELU(),
                nn.Linear(64, d),
            )
            nn.init.normal_(self.context_proj[-1].weight, std=0.01)
            nn.init.zeros_(self.context_proj[-1].bias)

        # Permutation-invariant DeepSets encoder for optional static covariates (B, S).
        self.static_enc = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.static_proj = nn.Linear(128, d, bias=False)
        nn.init.normal_(self.static_proj.weight, std=0.01)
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
        if self.uses_moments:
            self.bank.frame = GaborMoments(d, phase_interactions=cfg.experiment != "N21Moment")
        else:
            self.direct_proj = nn.Linear(d_tok, d, bias=False)
            self.retrieve = CovariateRetrieval(d, d_tok)
            self.periodic_read = PeriodicRetrieval(d, d_tok)
            self.innovation_ridge = FourierInnovationRidge(d, windows=cfg.ridge_windows)

        if cfg.channelwise_detrend:
            self.trend_proj = nn.Linear(3, d, bias=False)
            nn.init.zeros_(self.trend_proj.weight)

        if self.fused:
            if cfg.channelwise_detrend:
                raise ValueError("Fused channels require a single trend.")
            if self.uses_patch_gabor:
                self.patch_gabor = PatchGroupEncoder(
                    patch_size=8,
                    d_patch=256,
                    nhead=4,
                    d_ff=768,
                    num_layers=2,
                    d_tok=d_tok,
                    d_model=d,
                    d_sub=128,
                    dropout=cfg.dropout,
                )
            elif self.uses_dual_patch:
                # Dual path: Gabor sees target y alone; covariates go through 4-layer Time+Group Attention.
                self.dual_patch = PatchedTimeGroupBackbone(
                    d_model=384,
                    nhead=6,
                    d_ff=1024,
                    num_layers=4,
                    patch_size=16,
                    d_sub=96,
                    out_dim=d,
                    dropout=cfg.dropout,
                    zero_init_out=False,
                )
                nn.init.normal_(self.dual_patch.unpatch_fc2.weight, std=0.02)
                nn.init.zeros_(self.dual_patch.unpatch_fc2.bias)
            elif self.uses_cross_mix:
                self.cross_mixer = CrossChannelMixer(d_tok, cfg.max_context_length)
            else:
                self.triplet = nn.Linear(3, d_tok)
                self.absent_y = nn.Parameter(torch.zeros(d_tok))
            # Prune after initialization to keep the shared weights identical to
            # seeded AC runs. Only one stream reaches the latent blocks.
            self.horizon_read = None
            for block in self.lat_blocks:
                block.channel_attn = None
            self.role_emb = nn.Parameter(self.role_emb[:1].detach().clone())

        if self.uses_memory:
            self.memory = LagMemory(
                d_tok,
                d,
                full_range=self.full_range_memory,
                multi_lag=(
                    cfg.experiment
                    in (
                        "N27MultiLag",
                        "N29PatchGabor",
                        "N29PatchGaborCov",
                        "N30DualPure",
                        "N30DualCov",
                    )
                ),
                spike_head=(cfg.experiment == "N27SpikeHead"),
            )
        if self.uses_cov_match:
            self.cov_memory = CovariateMemory(
                d_tok, d, num_heads=(4 if cfg.experiment == "N27Cov4Head" else 1)
            )
        if self.uses_patch_cov:
            self.patch_cov = PatchedTimeGroupBackbone(
                d_model=256,
                nhead=4,
                d_ff=768,
                num_layers=2,
                patch_size=16,
                d_sub=64,
                out_dim=d,
                dropout=cfg.dropout,
                zero_init_out=True,
            )

    def _mix_before_gabor(
        self, x: torch.Tensor, observed: torch.Tensor, steps: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool observed pairs into one Gabor stream, keeping the target residual."""
        y_seen, cov_seen = observed[:, :1], observed[:, 1:]
        t = steps[:, None] / max(1, self.cfg.max_context_length)
        cov = x[:, 1:]
        triples = torch.cat((t.expand_as(cov), x[:, :1].expand_as(cov), cov), -1)
        pair = self.triplet(triples)
        # A missing target (including the horizon) differs from an observed zero.
        pair = pair + (~y_seen[..., None]) * self.absent_y.to(pair.dtype)
        pooled = pair.masked_fill(~cov_seen[..., None], 0).float().sum(1, keepdim=True)
        pooled = pooled / cov_seen.sum(1, keepdim=True).clamp_min(1)[..., None]
        residual = target.masked_fill(~y_seen[..., None], 0)
        return residual + pooled.to(target.dtype), observed.any(1, keepdim=True)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        future_coords: torch.Tensor,
        *,
        series_covar: torch.Tensor | None = None,
        static_covars: torch.Tensor | None = None,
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
        normalized, covars, detrender, scaler, trend = self._normalize(
            series,
            context,
            series_covar,
            queries,
            channelwise=self.cfg.channelwise_detrend,
            detrend_threshold=self.cfg.detrend_threshold,
        )
        x, observed = self._align(normalized, covars, queries.size(1))
        if self.is_chronos:
            return self._forward_chronos(
                series,
                x,
                observed,
                context,
                queries,
                detrender,
                scaler,
                static_covars=static_covars,
                labels=labels,
                return_asinh=return_asinh,
            )
        if self.uses_patch_gabor:
            target, last_target, last_index = self._embed(x[:, :1], observed[:, :1], length)
            values, bank_mask, ctx_p, fut_p, fut_skip = self.patch_gabor.encode(
                x, observed, context, queries
            )
            steps_p = torch.cat((ctx_p, fut_p), dim=1)
            valid = bank_mask.any(dim=-1)
            has_cov = valid[:, 1:].any(dim=1)
            latents, anchors, state, anchor_mask = self._encode(
                values, bank_mask, steps_p, ctx_p, fut_p
            )
            latents = latents + self.role_emb[:1].to(latents.dtype)[None, :, None, :]
            latents = self._mix(latents, valid, has_cov)
            decoded_p = self._decode(latents, fut_p, anchors, state, anchor_mask)[:, 0]
            forecast = self.patch_gabor.unpatch(decoded_p + fut_skip.to(decoded_p.dtype), queries.size(1))
            if self.uses_memory:
                forecast = forecast + self.memory(
                    target[:, 0], x[:, 0, :length, 0], observed[:, 0, :length], context, queries
                ).to(forecast.dtype)
            if self.uses_cov_match:
                forecast = forecast + self.cov_memory(
                    forecast, target[:, 0], x, observed, context, length
                ).to(forecast.dtype)
            static_feat = self._encode_static(static_covars)
            if static_feat is not None:
                forecast = forecast + static_feat
            forecast = forecast + self.post_ff(self.post_ff_norm(forecast))
            out_h = self.out_ln(forecast)
            logits = self.head(out_h)
            anchor_scale = torch.sigmoid(self.anchor_gate(out_h))
            preds_asinh = ordered_quantiles(
                logits, self.quantile_anchor, self.gap_scale, offset=anchor_scale * last_target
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
        steps = self._join_steps(context, queries) if x.size(2) > length else context
        # The local moments below still need individual channels and masks.
        if self.uses_dual_patch:
            # Gabor branch sees ONLY target history y (length T, 1 channel); covariates go through dual_patch.
            target, last_target, last_index = self._embed(x[:, :1, :length], observed[:, :1, :length], length)
            values = target
            bank_mask = observed[:, :1, :length]
            steps = context
        elif self.fused and x.size(1) > 1:
            target, last_target, last_index = self._embed(x[:, :1], observed[:, :1], length)
            if self.uses_cross_mix:
                values, bank_mask = self.cross_mixer(x, observed, steps, target, length)
            else:
                values, bank_mask = self._mix_before_gabor(x, observed, steps, target)
        else:
            values, last_target, last_index = self._embed(x, observed, length)
            bank_mask = observed
        valid = bank_mask.any(dim=-1)
        has_cov = valid[:, 1:].any(dim=1)
        latents, anchors, state, anchor_mask = self._encode(
            values, bank_mask, steps, context, queries
        )
        if trend is not None:
            offset = self.trend_proj(trend.to(self.trend_proj.weight.dtype))
            latents = latents + offset.to(latents.dtype).unsqueeze(2)
        # Assign target/covariate roles after the shared Gabor analysis.
        k = latents.size(1)
        if k == 1:
            latents = latents + self.role_emb[:1].to(latents.dtype)[None, :, None, :]
        else:
            role = torch.cat((self.role_emb[:1], self.role_emb[1:].expand(k - 1, -1)))
            latents = latents + role.to(latents.dtype)[None, :, None, :]
        latents = self._mix(latents, valid, has_cov)  # (B, K, M, D)
        decoded = self._decode(latents, queries, anchors, state, anchor_mask)  # (B, K, H, D)
        if self.uses_moments:
            if not self.uses_dual_patch and x.size(1) > 1 and x.size(2) > length:
                local = self.bank.frame(x, observed, context, queries, self.bank.omega)
                decoded = torch.cat((decoded[:, :1] + local[:, None], decoded[:, 1:]), dim=1)
            forecast = (
                decoded[:, 0] if self.horizon_read is None
                else self.horizon_read(decoded, valid, 0, has_cov=has_cov)
            )
        else:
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
            ctx_summary = self._context_summary(
                series, x, observed, context, last_index, detrender, scaler
            )
            ridge_feat = self.innovation_ridge(x, observed, context, queries)
            if ridge_feat is not None:
                forecast = forecast + ridge_feat
            forecast = forecast + self.context_proj(
                ctx_summary.to(self.context_proj[0].weight.dtype)
            )[:, None, :]
        if self.uses_memory:
            forecast = forecast + self.memory(
                values[:, 0], x[:, 0, :length, 0], observed[:, 0, :length], context, queries
            ).to(forecast.dtype)
        if self.uses_cov_match:
            forecast = forecast + self.cov_memory(
                forecast, values[:, 0], x, observed, context, length
            ).to(forecast.dtype)
        if self.uses_patch_cov and x.size(1) > 1:
            forecast = forecast + self.patch_cov(
                x, observed, context, queries
            ).to(forecast.dtype)
        if self.uses_dual_patch and x.size(1) > 1:
            forecast = forecast + self.dual_patch(
                x, observed, context, queries
            ).to(forecast.dtype)
        static_feat = self._encode_static(static_covars)
        if static_feat is not None:
            forecast = forecast + static_feat
        forecast = forecast + self.post_ff(self.post_ff_norm(forecast))
        out_h = self.out_ln(forecast)
        logits = self.head(out_h)
        anchor_scale = torch.sigmoid(self.anchor_gate(out_h))
        preds_asinh = ordered_quantiles(
            logits, self.quantile_anchor, self.gap_scale, offset=anchor_scale * last_target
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

    def _forward_chronos(
        self,
        series: torch.Tensor,
        x: torch.Tensor,
        observed: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
        detrender: LinearDetrender,
        scaler: Standardizer,
        *,
        static_covars: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_asinh: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        length = series.size(1)
        index = torch.arange(1, length + 1, device=x.device)
        last_index = (observed[:, 0, :length] * index).amax(dim=-1).sub(1).clamp_min(0)
        last_target = x[torch.arange(x.size(0), device=x.device), 0, last_index, :][:, None]
        forecast = self.chronos(x, observed, context, queries)
        if self.uses_memory:
            target_tokens = self.joint(x[:, :1, :length].to(self.joint[0].weight.dtype))
            target_tokens = target_tokens.masked_fill(~observed[:, :1, :length, None], 0)
            forecast = forecast + self.memory(
                target_tokens[:, 0],
                x[:, 0, :length, 0],
                observed[:, 0, :length],
                context,
                queries,
            ).to(forecast.dtype)
        static_feat = self._encode_static(static_covars)
        if static_feat is not None:
            forecast = forecast + static_feat
        out_h = self.out_ln(forecast)
        logits = self.head(out_h)
        anchor_scale = torch.sigmoid(self.anchor_gate(out_h))
        preds_asinh = ordered_quantiles(
            logits, self.quantile_anchor, self.gap_scale, offset=anchor_scale * last_target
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
    def _trend_features(det: LinearDetrender, stats: Standardizer) -> torch.Tensor:
        """Encode removed slope, historical level and residual divisor per channel."""
        return torch.cat((det.slope.asinh(), stats.mean.asinh(), stats.std.log()), dim=-1)

    @staticmethod
    def _normalize(
        series: torch.Tensor,
        context: torch.Tensor,
        series_covar: torch.Tensor | None,
        queries: torch.Tensor | None = None,
        *,
        channelwise: bool = False,
        detrend_threshold: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor | None, LinearDetrender, Standardizer, torch.Tensor | None]:
        """Detrend and standardize target history and covariates in FP32."""
        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=series.device.type, enabled=False),
        ):
            series_f = series.float()
            context_f = context.float()
            detrender = LinearDetrender(threshold=detrend_threshold)
            normalized, scaler = detrender.fit_and_standardize(series_f, context_f)
            trend = Perceiver._trend_features(detrender, scaler) if channelwise else None
            covars = None
            if series_covar is not None and series_covar.size(1):
                covars = series_covar.float()
                b, c, total, _ = covars.shape
                length = series.size(1)
                cov_det = LinearDetrender(threshold=detrend_threshold)
                ctx_bc = context_f[:, None].expand(b, c, length, 1).reshape(b * c, length, 1)
                past = covars[:, :, :length].reshape(b * c, length, 1)
                if channelwise:
                    history, scale = cov_det.fit_and_standardize(past, ctx_bc)
                    features = Perceiver._trend_features(cov_det, scale).view(b, c, 3)
                    trend = torch.cat((trend, features), dim=1)
                    history = history.view(b, c, length, 1)
                    stats = Standardizer(scale.mean.view(b, c, 1, 1), scale.std.view(b, c, 1, 1))
                    has_past = torch.isfinite(history).any(dim=2, keepdim=True)
                else:
                    # Preserve the target-dependent preprocessing of existing checkpoints.
                    cov_det.fit(past, ctx_bc)
                    gate = detrender.applied.expand(b, c, 1).reshape(b * c, 1, 1)
                    cov_det.slope = torch.where(gate, cov_det.slope, 0.0)
                    residual = cov_det.transform(past, ctx_bc).view(b, c, length, 1)
                    stats, has_past, _ = Standardizer.fit_with_stats(residual, dim=2, eps=1e-7)
                    history = stats.normalize(residual)
                future_values = covars[:, :, length:]
                covars = history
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
                    horizon = total - length
                    q_bc = q_f[:, None].expand(b, c, horizon, 1).reshape(b * c, horizon, 1)
                    residual = cov_det.transform(
                        future_values.reshape(b * c, horizon, 1), q_bc
                    ).view(b, c, horizon, 1)
                    # Centering a single observation or a constant scenario would erase its level.
                    future, _, varies = Standardizer.fit_with_stats(
                        residual, dim=2, eps=1e-7
                    )
                    use_future = ~has_past & varies
                    stats = Standardizer(
                        torch.where(use_future, future.mean, stats.mean),
                        torch.where(use_future, future.std, stats.std),
                    )
                    covars = torch.cat((history, stats.normalize(residual)), dim=2)
        return normalized, covars, detrender, scaler, trend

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed scalar values and retain the last observed target and its index."""
        values = self.joint(x)
        index = torch.arange(1, length + 1, device=x.device)
        last_index = (observed[:, 0, :length] * index).amax(dim=-1).sub(1).clamp_min(0)
        last_target = x[torch.arange(x.size(0), device=x.device), 0, last_index, :]
        return values, last_target[:, None], last_index

    def _context_summary(
        self,
        series: torch.Tensor,
        x: torch.Tensor,
        observed: torch.Tensor,
        context: torch.Tensor,
        last_index: torch.Tensor,
        detrender: LinearDetrender,
        scaler: Standardizer,
    ) -> torch.Tensor:
        """Compute scale-invariant cutoff micro-EMAs (6) + global target statistics (8) in FP32."""
        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=series.device.type, enabled=False),
        ):
            b, length, _ = series.shape
            obs_y = observed[:, 0, :length]
            x_y = x[:, 0, :length, 0].float()
            t_y = context[..., 0].float()
            series_f = series[..., 0].float()
            b_idx = torch.arange(b, device=x.device)

            # High-resolution cutoff features (invariant to inserted unobserved timestamps).
            last_val = x_y[b_idx, last_index]
            last_t = t_y[b_idx, last_index]
            last_age = torch.log1p((-last_t).clamp_min(0.0)) / 8.0
            w_y = self.bank._per_channel_quadrature_dt(context, obs_y)[..., 0].float()
            dt_last = (t_y - last_t[:, None]).clamp_max(0.0)
            taus = x_y.new_tensor((0.5, 1.5, 4.0)).view(1, 3, 1)
            ew = (dt_last[:, None, :] / taus).clamp_min(-40.0).exp() * w_y[:, None, :]
            emas = (ew * x_y[:, None, :]).sum(dim=-1) / ew.sum(dim=-1).clamp_min(1e-6)
            spike = last_val - emas[:, 2]

            # Global scale/trend/domain context from target history only.
            obs_count = obs_y.float().sum(dim=1).clamp_min(1.0)
            det_applied = detrender.applied.view(b).float()
            det_r2 = detrender.r2.view(b).float()
            det_slope = torch.asinh(detrender.norm_slope.view(b).float())
            zero_frac = ((series_f == 0.0) & obs_y).float().sum(dim=1) / obs_count
            nonneg = ((series_f >= 0.0) | ~obs_y).all(dim=1).float()
            zero_floor = (
                torch.asinh((-scaler.mean.view(b) / scaler.std.view(b)).clamp(-1e4, 1e4))
                * nonneg
            )
            obs_ratio = obs_count / float(length)
            log_obs = torch.log1p(obs_count) / 9.0

            return torch.stack(
                (
                    last_val,
                    last_age,
                    emas[:, 0],
                    emas[:, 1],
                    emas[:, 2],
                    spike,
                    det_applied,
                    det_r2,
                    det_slope,
                    zero_frac,
                    nonneg,
                    zero_floor,
                    obs_ratio,
                    log_obs,
                ),
                dim=-1,
            )

    def _encode_static(self, static_covars: torch.Tensor | None) -> torch.Tensor | None:
        """Encode optional static covariates `(B, S)` or `(B, S, 1)` via masked DeepSets pooling."""
        if static_covars is None:
            return None
        s = static_covars[..., 0] if static_covars.ndim == 3 else static_covars
        if s.size(1) == 0:
            return None
        obs = torch.isfinite(s)
        has_s = obs.any(dim=1, keepdim=True)
        s_val = torch.asinh(s.float().masked_fill(~obs, 0.0)).unsqueeze(-1)
        dtype = self.static_enc[0].weight.dtype
        h = self.static_enc(s_val.to(dtype))
        obs_f = obs.to(dtype).unsqueeze(-1)
        h_mean = (h * obs_f).sum(dim=1) / obs_f.sum(dim=1).clamp_min(1.0)
        h_peak = (h.abs() * obs_f).amax(dim=1)
        feat = self.static_proj(torch.cat((h_mean, h_peak), dim=-1))
        return feat.masked_fill(~has_s, 0.0)[:, None, :]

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
