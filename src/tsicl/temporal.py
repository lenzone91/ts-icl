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
        if not torch.isfinite(combined).all() or not torch.equal(
            context, combined[:, :length]
        ):
            raise ValueError("query_coords must be finite and start with coords_c.")
        if (context[:, 1:] < context[:, :-1]).any():
            raise ValueError("Context timestamps must be chronological.")
        if covariate_coords is not None:
            expected = (
                combined
                if covariates is not None and covariates.shape[2] > length
                else context
            )
            if (
                covariates is None
                or covariate_coords.shape != expected.shape
                or not torch.equal(covariate_coords, expected)
            ):
                raise ValueError(
                    "Covariate coordinates must align with the target and forecast grid."
                )

    @staticmethod
    def from_coords(
        context: torch.Tensor, queries: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Measure both grids in median history steps from the cutoff."""
        # Preserve small intervals at Unix-scale offsets until after normalization.
        context, queries = context.double(), queries.double()
        end = context.amax(dim=1, keepdim=True)
        if context.shape[1] > 1:
            gaps = context.diff(dim=1).abs().clamp_min(1e-7)
            step = gaps.median(dim=1, keepdim=True).values
        else:
            step = torch.ones_like(end)
        return ((context - end) / step).float(), ((queries - end) / step).float()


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


def _gabor_periods(
    count: int, low: float, high: float, include_max: bool
) -> torch.Tensor:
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


class ScalarGabor(nn.Module):
    """Causal scalar moments at the last observation of each contiguous block."""

    def __init__(self, frequencies: int, cycles: float):
        super().__init__()
        half = frequencies // 2
        periods = torch.cat(
            (
                _gabor_periods(half, 2, 36, False),
                _gabor_periods(frequencies - half, 36, 2048, True),
            )
        )
        self.register_buffer("periods", periods)
        self.cycles = cycles

    @staticmethod
    def _quadrature_dt(t_step: torch.Tensor) -> torch.Tensor:
        """Use preceding intervals, with one median step for the first observation."""
        dt = t_step.diff(dim=1).abs().clamp_min(1e-4)
        return torch.cat((torch.ones_like(t_step[:, :1]), dt), dim=1)

    @staticmethod
    def _quadrature_dt_right(t_step: torch.Tensor) -> torch.Tensor:
        """Use succeeding intervals, with one median step for the last observation."""
        dt = t_step.diff(dim=1).abs().clamp_min(1e-4)
        return torch.cat((dt, torch.ones_like(t_step[:, -1:])), dim=1)

    @staticmethod
    def _exponential_weights(
        offset: torch.Tensor, dt: torch.Tensor, tau: torch.Tensor
    ) -> torch.Tensor:
        """Integrate the exponential envelope over each interval, keeping phase at its endpoint."""
        duration = -tau * torch.expm1(-dt / tau)
        return (offset / tau).clamp_max(0).exp() * duration

    def forward(
        self,
        x,
        seen,
        time,
        count,
        *,
        bidirectional: bool = False,
        edges: torch.Tensor | None = None,
    ):
        """Return (B,A,K,F,3) moments, validity and anchor indices, in FP32."""
        with torch.autocast(x.device.type, enabled=False):
            return self._project(
                x.float(),
                seen,
                time.float(),
                count,
                bidirectional=bidirectional,
                edges=edges,
            )

    @staticmethod
    def _anchor_edges(length: int, count: int, device: torch.device) -> torch.Tensor:
        """Place denser anchors near the cutoff and wider blocks in the distant past."""
        a = min(count, length)
        if a == length:
            return torch.arange(a + 1, device=device)
        u = torch.linspace(0.0, 1.0, a + 1, device=device, dtype=torch.float64)
        extra = ((1.0 - (1.0 - u).square()) * (length - a)).round().long()
        return torch.arange(a + 1, device=device) + extra

    @staticmethod
    def _future_anchor_edges(
        length: int, count: int, device: torch.device
    ) -> torch.Tensor:
        """Place denser future anchors near the cutoff and wider blocks farther ahead."""
        a = min(count, length)
        if a == length:
            return torch.arange(a + 1, device=device)
        u = torch.linspace(0.0, 1.0, a + 1, device=device, dtype=torch.float64)
        extra = (u.square() * (length - a)).round().long()
        return torch.arange(a + 1, device=device) + extra

    def _project(
        self,
        x,
        seen,
        time,
        count,
        *,
        bidirectional: bool = False,
        edges: torch.Tensor | None = None,
    ):
        b, k, length = x.shape
        if edges is None:
            edges = self._anchor_edges(length, count, x.device)
        a = edges.numel() - 1
        starts_idx = edges[:-1]
        ends = edges[1:] - 1
        max_span = int(edges.diff().max().item())
        idx = starts_idx[:, None] + torch.arange(max_span, device=x.device)
        valid = idx <= ends[:, None]
        idx = idx.clamp_max(length - 1)
        anchors = time[:, ends]
        tau = self.periods * self.cycles
        phase = time * (2 * math.pi / self.periods)
        cos_idx = phase.cos()[:, idx]
        sin_idx = phase.sin()[:, idx]
        samples = torch.cat((seen.float(), x.masked_fill(~seen, 0)), 1)
        block_samples = samples[:, :, idx].transpose(1, 2)

        dt_left = self._quadrature_dt(time)
        w_left = (
            self._exponential_weights(
                time[:, idx] - anchors.unsqueeze(2), dt_left[:, idx], tau
            )
            * valid[..., None]
        )
        basis_left = torch.cat((w_left, w_left * cos_idx, w_left * sin_idx), -1)
        left_sums = (block_samples @ basis_left).view(b, a, 2 * k, 3, -1)

        # Parallel prefix: merge preceding spans decayed to each anchor.
        span = 1
        while span < a:
            decay = ((anchors[:, :-span] - anchors[:, span:]) / tau).clamp_max(0).exp()
            tail = left_sums[:, span:] + left_sums[:, :-span] * decay[:, :, None, None, :]
            left_sums = torch.cat((left_sums[:, :span], tail), 1)
            span *= 2

        if bidirectional and a > 1:
            block_starts = time[:, starts_idx]
            dt_right = self._quadrature_dt_right(time)
            w_right = (
                self._exponential_weights(
                    block_starts.unsqueeze(2) - time[:, idx], dt_right[:, idx], tau
                )
                * valid[..., None]
            )
            basis_right = torch.cat((w_right, w_right * cos_idx, w_right * sin_idx), -1)
            right_sums = (block_samples @ basis_right).view(b, a, 2 * k, 3, -1)

            # Parallel suffix: merge succeeding spans decayed back to each block start.
            span = 1
            while span < a:
                decay = (
                    ((block_starts[:, :-span] - block_starts[:, span:]) / tau)
                    .clamp_max(0)
                    .exp()
                )
                head = (
                    right_sums[:, :-span]
                    + right_sums[:, span:] * decay[:, :, None, None, :]
                )
                right_sums = torch.cat((head, right_sums[:, -span:]), 1)
                span *= 2

            gap_decay = (
                ((anchors[:, :-1] - block_starts[:, 1:]) / tau).clamp_max(0).exp()
            )
            shifted_right = right_sums[:, 1:] * gap_decay[:, :, None, None, :]
            sums = torch.cat((left_sums[:, :-1] + shifted_right, left_sums[:, -1:]), 1)
        else:
            sums = left_sums

        mask_sums, value_sums = sums.chunk(2, 2)
        mass, cos, sin = mask_sums.unbind(3)
        total, xc, xs = value_sums.unbind(3)
        denom = mass.clamp_min(1e-12)
        mu = total / denom
        cells = torch.stack(
            (2 * (xc - mu * cos) / denom, 2 * (xs - mu * sin) / denom, mu), -1
        )
        return cells, mass > 1e-12, ends


class HarmonicDecoder(nn.Module):
    """Synthesize gated, damped target harmonics at query times from cutoff Gabor moments."""

    def __init__(self, d_model: int, periods: torch.Tensor, cycles: float) -> None:
        super().__init__()
        f = periods.numel()
        omega = 2 * math.pi / periods
        gaps = omega.diff().abs()
        max_dw = 0.5 * torch.cat(
            (gaps[:1], torch.minimum(gaps[:-1], gaps[1:]), gaps[-1:])
        )
        self.register_buffer("omega", omega)
        self.register_buffer("tau", (periods * cycles).clamp_min(1.0))
        self.register_buffer("max_dw", max_dw)
        self.mod = nn.Linear(d_model, 3 * f)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.mod.bias.data[:f].fill_(-3.0)
        self.to_latent = nn.Linear(f, d_model, bias=False)
        nn.init.normal_(self.to_latent.weight, std=0.01)

    def forward(
        self,
        cutoff_latent: torch.Tensor,
        cutoff_moments: torch.Tensor,
        cutoff_valid: torch.Tensor,
        queries: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (scalar_residual (B,H,1), latent_features (B,H,D))."""
        with torch.autocast(cutoff_latent.device.type, enabled=False):
            gate_raw, decay_raw, dw_raw = self.mod(cutoff_latent.float()).chunk(
                3, dim=-1
            )
            gate = 1.5 * torch.sigmoid(gate_raw) * cutoff_valid.float()
            decay = 2.0 * torch.sigmoid(decay_raw)
            omega_eff = self.omega + torch.tanh(dw_raw) * self.max_dw
            t_q = queries.float()
            env = (
                (-(t_q.clamp_min(0.0) / self.tau) * decay[:, None, :])
                .clamp_min(-30.0)
                .exp()
            )
            angle = t_q * omega_eff[:, None, :]
            c = cutoff_moments[..., 0].float()[:, None, :]
            s = cutoff_moments[..., 1].float()[:, None, :]
            comp = gate[:, None, :] * env * (c * angle.cos() + s * angle.sin())
            scalar = comp.sum(dim=-1, keepdim=True)
        features = self.to_latent(comp.to(cutoff_latent.dtype))
        return scalar, features
