"""Perceiver forecaster for continuous time series."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .covariates import ChannelBlock, HorizonRead, ValueMemory
from .experiments import Retrieval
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

    experiment: str = "A0"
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
    phase_checkpoint_threshold: int = 4096

    def __post_init__(self):
        if self.num_latents < 12 or self.num_latent_layers < 1:
            raise ValueError("Expected at least 12 latents and one processing block.")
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
        ab, _, extra = cfg.experiment.partition("+")
        self.ab = ab
        self.simple = ab == "A5" or ab.startswith("C")
        if self.simple:
            self.m_low = cfg.num_latents
        self.m_mid = (cfg.num_latents - self.m_low) // 2
        self.m_high = cfg.num_latents - self.m_low - self.m_mid
        self.m_tot = cfg.num_latents

        basis = nn.Linear(1, 64)
        self.val_enc = ScalarValueEncoding(d, basis)
        self.wave_val_enc = ScalarValueEncoding(d, basis)
        self.role_emb = nn.Parameter(torch.randn(3, d) * 0.2)

        # Group 1: Scale-balanced physical log-step recency + exact multi-scale causal EMA level anchors
        self.low_time_enc = BandFourierEncoding(d, min_cycles=0.25, max_cycles=4.0, num_bands=16, include_linear_t=True)
        self.trend_proj = nn.Linear(1, d, bias=False)
        nn.init.normal_(self.trend_proj.weight, std=0.05)
        self.low_latents = nn.Parameter(torch.randn(1, self.m_low, d) * 0.05)
        anchors = torch.linspace(0.0, 1.0, self.m_low, dtype=torch.float32).view(1, self.m_low, 1)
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

        self.value_memory = ValueMemory(d, cfg.nhead, cfg.d_ff, cfg.dropout)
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

        # Drop unused modules after initialization to preserve paired random draws.
        if self.simple:
            del self.phase_bank, self.mid_bank, self.high_bank, self.wave_val_enc
        if ab in ("A1","T1","T2","T3","ABT"):
            del self.trend_proj
        if ab in ("A2","T2","T3","ABT"):
            del self.low_time_enc
        if ab in ("A3", "ABT"):
            del self.wave_val_enc
            for bank in (self.mid_bank, self.high_bank):
                del bank.scalar_gate_head
        if ab in ("A4", "ABT"):
            del self.phase_bank
        if ab in ("A6", "ABT"):
            del self.ema_anchor
        if ab in ("A7", "ABT"):
            del self.value_memory
        if ab in ("B3", "B4", "T3"):
            self.joint = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, d))
        if ab in ("B5", "B6") or extra in ("memory","periodic"):
            self.retrieve = Retrieval(d, ab == "B6" or extra == "periodic")
        if ab == "ABT":
            # Share the B3/B4 tokenizer, and apply both retrieval heads to the same query.
            self.joint = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, d))
            self.retrieve = Retrieval(d, periodic=False)
            self.periodic_read = Retrieval(d, periodic=True)
        if ab == "C1":
            for layer in (self.low_enc, self.low_dec):
                layer.attn.temporal_log_slope = None
        if ab == "C3":
            self.low_anchors = nn.Parameter(self.low_anchors.clone())
            self.low_enc.attn.log_precision = nn.Parameter(torch.linspace(-2, 3, self.m_low))
        if ab in ("C2", "C_3", "C_4", "C_5"):
            groups = 2 if ab == "C2" else int(ab[-1])
            chunks = torch.tensor_split(torch.arange(self.m_low), groups)
            spans = torch.logspace(-1, 0, groups)
            self.low_anchors.copy_(torch.cat([
                torch.linspace(1-scale, 1, len(chunk)) for scale, chunk in zip(spans, chunks)
            ]).view_as(self.low_anchors))
            precision = torch.cat([-2*scale.log().expand(len(chunk)) for scale, chunk in zip(spans, chunks)])
            self.low_enc.attn.register_buffer("log_precision", precision)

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
        cover T or T + H steps, with NaN for any unavailable segment.
        """
        batch, length, _ = series.shape
        context, queries = TimeGrid.from_coords(coords, future_coords)
        horizon = future_coords.shape[1]
        # Only the target history enters the model. Query labels are never inputs.
        channels = series.unsqueeze(1)
        valid = mask.any(dim=1, keepdim=True)
        has_future = False
        if series_covar is not None and series_covar.shape[1] > 0:
            total = series_covar.shape[2]
            if total not in (length, length + horizon):
                raise ValueError("Covariates must cover history or history plus horizon.")
            has_future = total > length
            valid = torch.cat((valid, torch.isfinite(series_covar[..., 0]).any(-1)), dim=1)
            if has_future:
                channels = nn.functional.pad(channels, (0, 0, 0, horizon), value=torch.nan)
            channels = torch.cat((channels, series_covar), dim=1)

        k = channels.size(1)
        observed = torch.isfinite(channels[..., 0]) & valid.unsqueeze(-1)
        observed[:, 0, :length] = mask
        x = torch.asinh(channels.masked_fill(~observed.unsqueeze(-1), 0))
        values = self.val_enc(x)
        query_time = self._time_tokens(queries)
        time = self._time_tokens(context)
        steps, logs = context.steps, context.log_steps
        if has_future:
            time = torch.cat((time, query_time), dim=1)
            steps = torch.cat((steps, queries.steps), dim=1)
            logs = torch.cat((logs, queries.log_steps), dim=1)

        # One shared encoder over B*K trajectories. Temporal coordinates stay
        # relative to the target origin, including for partly observed channels.
        if self.ab in ("B3", "T3", "ABT"):
            # Use only earlier valid history, even with permuted query rows.
            index = torch.arange(length, device=x.device)
            last = (observed[:, :, :length] * (index + 1)).cummax(-1).values
            prev = nn.functional.pad(last[:, :, :-1], (1, 0))
            prev = nn.functional.pad(prev, (0, x.size(2)-length))
            delta = x - x.gather(2, (prev-1).clamp_min(0).unsqueeze(-1))
            features = [x, delta.masked_fill(prev[..., None] == 0, 0)]
            if self.ab == "ABT":
                features.append((steps[:, None] / 8192.).expand_as(x))
            values = values + self.joint(torch.cat(features, -1))
        if self.ab == "B4":
            values = values + self.joint(torch.cat((x, logs[:, None].expand_as(x)), -1))
        role = torch.cat((self.role_emb[:1], self.role_emb[1:2].expand(k - 1, -1)))
        role = role[None, :, None, :]
        tokens = (values + role).flatten(0, 1)
        scalar = x.flatten(0, 1)
        seen = observed.flatten(0, 1)
        grid = across_channels(steps, k)
        log_grid = across_channels(logs, k)
        # Always span the history, even for an empty channel. A collapsed
        # grid makes the Gaussian decoder bias ill-conditioned in BF16.
        if self.ab in ("T1", "ABT"):
            log_grid = grid
        low_grid = log_grid
        if has_future:
            low_grid = torch.cat(
                (
                    log_grid[:, :length],
                    log_grid[:, length:].masked_fill(~seen[:, length:, None], 0),
                ),
                dim=1,
            )
        start = low_grid.amin(dim=1, keepdim=True)
        end = low_grid.amax(dim=1, keepdim=True)
        anchors = start + self.low_anchors * (end - start).clamp_min(0.1)
        ema = 0 if self.ab in ("A6", "ABT") else self.ema_anchor(scalar[:, :length], grid[:, :length], mask=seen[:, :length])
        low_queries = (self.low_latents + role).expand(batch, -1, -1, -1).flatten(0, 1)
        low = self.low_enc(
            low_queries,
            tokens + across_channels(time, k),
            kv_mask=seen,
            q_coords=anchors,
            kv_coords=low_grid,
        )
        low = self.low_enc_ln(low + ema)
        # Query rows may be interleaved or permuted. Only the chronological
        # history has neighbor-based integration weights.
        if self.simple:
            raw_mid = raw_high = None
            z = low.unflatten(0, (batch, k))
        else:
            dt = self.mid_bank._quadrature_dt(context.steps)
            if has_future:
                dt = torch.cat((dt, torch.ones_like(queries.steps)), dim=1)
            weights = across_channels(dt, k) * seen.unsqueeze(-1)
            mid, raw_mid = self.mid_bank.encode(tokens, grid, weights, scalar)
            high, raw_high = self.high_bank.encode(tokens, grid, weights, scalar)
            z = torch.cat((low, mid, high), dim=1).unflatten(0, (batch, k))

        for block in self.lat_blocks:
            if (
                self.training
                and torch.is_grad_enabled()
                and batch * k * self.m_tot >= self.cfg.latent_checkpoint_threshold
            ):
                z = checkpoint(block, z, valid, use_reentrant=False)
            else:
                z = block(z, valid)

        decoded = self._decode(
            self.lat_ln(z.flatten(0, 1)),
            scalar,
            seen,
            grid,
            across_channels(queries.steps, k),
            across_channels(queries.steps if self.ab in ("T1", "ABT") else queries.log_steps, k),
            across_channels(query_time, k),
            anchors,
            ema,
            raw_mid,
            raw_high,
        )
        decoded = decoded.unflatten(0, (batch, k))
        temporal = 0
        if k > 1 and self.ab not in ("A7", "ABT"):
            temporal = self.value_memory(decoded[:, 0], values[:, 1:], observed[:, 1:], time, steps, length)
        if self.ab in ("B1", "ABT") and has_future:
            direct = values[:, 1:, length:].masked_fill(~observed[:, 1:, length:, None], 0)
            temporal = temporal + direct
        q = self.horizon_read(decoded, valid, temporal)
        if hasattr(self, "retrieve"):
            if not has_future:
                time = torch.cat((time, query_time), 1)
                steps = torch.cat((steps, queries.steps), 1)
                values = nn.functional.pad(values, (0, 0, 0, horizon))
                observed = nn.functional.pad(observed, (0, horizon))
            update = self.retrieve(q, values, observed, time, steps, mask)
            if self.ab == "ABT":
                update = update + self.periodic_read(q, values, observed, time, steps, mask)
            q = q + update
        out = ordered_quantiles(self.head(self.out_ln(q)), self.quantile_anchor, self.gap_scale)
        if self.ab in ("B2", "ABT"):
            last = (mask * torch.arange(length, device=x.device)).amax(-1)
            out = out + x[torch.arange(batch, device=x.device), 0, last, :][:, None]
        return out

    def _time_tokens(self, grid):
        if self.ab == "T1":
            return self.low_time_enc(grid.steps / 8192.)
        if self.ab in ("T2", "T3", "ABT"):
            return grid.steps.new_zeros((*grid.steps.shape[:2], self.cfg.d_model))
        if self.ab == "A1":
            return self.low_time_enc(grid.log_steps)
        if self.ab == "A2":
            return self.trend_proj(grid.normalized)
        return self.low_time_enc(grid.log_steps) + self.trend_proj(grid.normalized)

    def _decode(
        self,
        zt,
        y_asinh,
        mask,
        steps,
        query_steps,
        query_logs,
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
                q_coords=query_logs,
                kv_coords=anchors,
            )
            + ema_emb
        )
        if self.simple:
            return q_low
        q_mid, yw_mid = self.mid_bank.decode(zt[:, self.m_low : self.m_low + self.m_mid], raw_mid, query_steps)
        q_high, yw_high = self.high_bank.decode(zt[:, self.m_low + self.m_mid :], raw_high, query_steps)
        q = q_low + q_mid + q_high
        if self.ab not in ("A3", "ABT"):
            y_wave = (yw_mid + yw_high).clamp(-10.0, 10.0)
            q = q + self.wave_val_enc(y_wave.to(q.dtype))
        if self.ab in ("A4", "ABT"):
            return q

        z_summary = zt.mean(dim=1)
        q_phase = self.phase_bank(
            y_asinh,
            steps,
            query_steps,
            mask,
            self.high_bank.omega,
            raw_high,
            self.mid_bank.omega,
            raw_mid,
            z_summary,
        )
        return q + q_phase
