"""History-relative time coordinates and periodic representations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class TimeGrid:
    @staticmethod
    def validate(context, combined, covariate_coords, covariates):
        """The combined grid must start with the actual history, even for interleaved queries."""
        length = context.shape[1]
        if not torch.isfinite(combined).all() or not torch.equal(context, combined[:, :length]):
            raise ValueError("query_coords must be finite and start with coords_c.")
        if (context[:, 1:] < context[:, :-1]).any():
            raise ValueError("Context timestamps must be chronological.")
        if covariate_coords is not None:
            expected = combined if covariates is not None and covariates.shape[2] > length else context
            if (
                covariates is None
                or covariate_coords.shape != expected.shape
                or not torch.equal(covariate_coords, expected)
            ):
                raise ValueError("Covariate coordinates must align with the target and forecast grid.")

    @staticmethod
    def from_coords(context: torch.Tensor, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Measure both grids in median history steps from the cutoff."""
        end = context.amax(dim=1, keepdim=True)
        if context.shape[1] > 1:
            gaps = context.diff(dim=1).abs().clamp_min(1e-7)
            step = gaps.median(dim=1, keepdim=True).values
        else:
            step = torch.ones_like(end)
        return (context - end) / step, (queries - end) / step


# Priority matters for small banks. Daily, weekly and annual cycles come first.
_CALENDAR_PERIODS = (
    24.0,
    7.0,
    168.0,
    365.0,
    12.0,
    96.0,
    52.0,
    48.0,
    336.0,
    6.0,
    84.0,
    8.0,
    14.0,
    28.0,
    4.0,
    56.0,
    42.0,
    33.6,
    32.0,
    30.0,
    21.0,
    16.0,
    4.8,
    3.5,
    2.3333,
)


def _gabor_periods(count: int, low: float, high: float, include_max: bool) -> torch.Tensor:
    """Reserve calendar periods, then bisect the largest remaining log-frequency gaps."""
    calendar = [p for p in _CALENDAR_PERIODS if low < p < high]
    # The upper endpoint can belong to the next bank. Keep it as a boundary
    # during subdivision so the last interval still receives its fair share.
    size = count if include_max else count + 1
    periods = sorted([low, high, *calendar[: size - 2]])
    while len(periods) < size:
        left, right = max(zip(periods, periods[1:]), key=lambda pair: pair[1] / pair[0])
        periods.append(math.sqrt(left * right))
        periods.sort()
    return torch.tensor(periods[:count], dtype=torch.float32)


SpectralState = tuple[torch.Tensor, torch.Tensor]


class GatedCausalGaborBank(nn.Module):
    """Encode and decode causal spectral features with a gated constant-Q Gabor bank."""

    def __init__(
        self,
        d_model: int,
        num_latents: int = 32,
        min_period: float = 2.0,
        max_period: float = 2048.0,
        init_q_cycles: float = 6.0,
        include_max: bool = True,
    ) -> None:
        super().__init__()
        self.M = num_latents
        self.d_model = d_model

        periods = _gabor_periods(num_latents, min_period, max_period, include_max)
        omega = (2.0 * math.pi) / periods
        self.register_buffer("omega", omega, persistent=True)
        self.raw_q = nn.Parameter(torch.full((num_latents,), math.log(init_q_cycles)))

        self.in_norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model, bias=False)
        self.pair_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.amp_proj = nn.Linear(8, d_model, bias=False)
        self.freq_emb = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.05)

        self.gate_head = nn.Linear(d_model, 1)
        nn.init.constant_(self.gate_head.bias, -2.5)
        self.delta_pair = nn.Linear(d_model, 2 * d_model, bias=False)
        nn.init.normal_(self.delta_pair.weight, std=0.01)
        self.dec_scale = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _quadrature_dt(t_step: torch.Tensor) -> torch.Tensor:
        if t_step.shape[1] <= 1:
            return torch.ones_like(t_step)
        diffs = (t_step[:, 1:] - t_step[:, :-1]).abs().clamp(min=1e-4)
        left = torch.cat([diffs[:, :1], diffs], dim=1)
        right = torch.cat([diffs, diffs[:, -1:]], dim=1)
        return (0.5 * (left + right)).clamp(0.1, 10.0)

    def encode(
        self,
        val_tokens: torch.Tensor,
        t_step: torch.Tensor,
        dt_w: torch.Tensor,
    ) -> tuple[torch.Tensor, SpectralState]:
        """Rolling Gabor projection over 4 windows, with phase fixed at the target origin."""
        h = self.in_norm(val_tokens)
        t_f = t_step.float()
        bk, length, _ = t_f.shape
        omega = self.omega.float().view(1, 1, self.M)
        period = (2.0 * math.pi) / omega
        q_cycles = self.raw_q.exp().clamp(2.0, 24.0).view(1, 1, self.M)
        tau = (q_cycles * period).clamp(min=1.0)

        t_start = t_f.amin(dim=1, keepdim=True).clamp_max(0.0)
        wins = [
            (-((t_f - t_start * frac).abs() / tau).clamp(max=30.0)).exp() * dt_w
            for frac in (0.75, 0.50, 0.25)
        ]
        # Most recent window (t = 0) decays into history and keeps known horizon points at unit envelope.
        wins.append((t_f / tau).clamp(min=-30.0, max=0.0).exp() * dt_w)
        w_count = len(wins)
        win_all = torch.stack(wins, dim=1).permute(0, 1, 3, 2).reshape(bk, w_count * self.M, length)
        denom = win_all.sum(dim=2, keepdim=True).clamp(min=1e-6)

        angles = t_f * omega
        cos_rep = angles.cos().transpose(1, 2).repeat(1, w_count, 1)
        sin_rep = angles.sin().transpose(1, 2).repeat(1, w_count, 1)
        cos_w = cos_rep * win_all
        sin_w = sin_rep * win_all
        cos_mean = cos_w.sum(dim=2, keepdim=True) / denom
        sin_mean = sin_w.sum(dim=2, keepdim=True) / denom

        # The bias-free projection commutes with the weighted sum. Project
        # 2*W*M coefficients rather than every timestamp, including in backward.
        weights = torch.cat(
            (
                2 * (cos_w - cos_mean * win_all) / denom,
                2 * (sin_w - sin_mean * win_all) / denom,
            ),
            dim=1,
        )
        projected = self.in_proj(torch.bmm(weights, h)).float()
        c_all, s_all = projected.chunk(2, dim=1)
        c_all = c_all.view(bk, w_count, self.M, self.d_model)
        s_all = s_all.view(bk, w_count, self.M, self.d_model)
        c_raw, s_raw = c_all[:, -1], s_all[:, -1]

        amp_w = (c_all.pow(2).mean(dim=-1, keepdim=True) + s_all.pow(2).mean(dim=-1, keepdim=True) + 1e-8).sqrt()
        snr_w = amp_w / amp_w.mean(dim=2, keepdim=True).clamp(min=1e-4)
        amp_feats = torch.cat([torch.log1p(amp_w), torch.log1p(snr_w)], dim=-1)
        amp_feats = amp_feats.permute(0, 2, 1, 3).reshape(bk, self.M, 2 * w_count)
        z_spec = (
            self.pair_proj(torch.cat([c_raw, s_raw], dim=-1).to(val_tokens.dtype))
            + self.amp_proj(amp_feats.to(val_tokens.dtype))
            + self.freq_emb.to(val_tokens.dtype)
        )
        return z_spec, (c_raw, s_raw)

    def decode(
        self,
        z_spectral: torch.Tensor,
        raw_state: SpectralState,
        t_step_query: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize gated vector features at the requested phases."""
        _, M, D = z_spectral.shape
        c_raw, s_raw = raw_state

        gate = torch.sigmoid(self.gate_head(z_spectral)).float()
        dcs = self.delta_pair(z_spectral).float()
        dc = 0.5 * torch.tanh(dcs[..., :D])
        ds = 0.5 * torch.tanh(dcs[..., D:])
        c_eff = gate * (c_raw + dc)
        s_eff = gate * (s_raw + ds)

        omega = self.omega.float().view(1, 1, M)
        angles = t_step_query.float() * omega
        cos_q, sin_q = angles.cos(), angles.sin()
        out_feat = torch.bmm(cos_q, c_eff) + torch.bmm(sin_q, s_eff)
        out_feat = (out_feat * (self.dec_scale.float() / math.sqrt(M))).to(z_spectral.dtype)
        return out_feat
