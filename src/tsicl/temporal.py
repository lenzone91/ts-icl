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
    def _exponential_weights(
        offset: torch.Tensor, dt: torch.Tensor, tau: torch.Tensor
    ) -> torch.Tensor:
        """Integrate the exponential envelope over each preceding interval, keeping phase at its endpoint."""
        duration = -tau * torch.expm1(-dt / tau)
        return (offset / tau).clamp_max(0).exp() * duration

    def forward(self, x, seen, time, count):
        """Return (B,A,K,F,3) moments, validity and anchor indices, in FP32."""
        with torch.autocast(x.device.type, enabled=False):
            return self._project(x.float(), seen, time.float(), count)

    def _project(self, x, seen, time, count):
        b, k, length = x.shape
        a = min(count, length)
        # Disjoint blocks of floor/ceil(T/A) observations, including the cutoff.
        edges = torch.arange(a + 1, device=x.device) * length // a
        ends = edges[1:] - 1
        idx = edges[:-1, None] + torch.arange(math.ceil(length / a), device=x.device)
        valid = idx <= ends[:, None]
        idx = idx.clamp_max(length - 1)
        anchors = time[:, ends]
        tau = self.periods * self.cycles
        phase = time * (2 * math.pi / self.periods)
        dt = self._quadrature_dt(time)
        weights = self._exponential_weights(
            time[:, idx] - anchors.unsqueeze(2), dt[:, idx], tau
        )
        weights = weights * valid[..., None]
        basis = torch.cat(
            (weights, weights * phase.cos()[:, idx], weights * phase.sin()[:, idx]), -1
        )
        # Same basis for every variable. Accumulate mass, cos, sin for masks and values.
        samples = torch.cat((seen.float(), x.masked_fill(~seen, 0)), 1)
        local = samples[:, :, idx].transpose(1, 2) @ basis
        sums = local.view(b, a, 2 * k, 3, -1)

        # Parallel prefix: at each round merge the preceding span, decayed to this anchor.
        span = 1
        while span < a:
            decay = ((anchors[:, :-span] - anchors[:, span:]) / tau).exp()
            tail = sums[:, span:] + sums[:, :-span] * decay[:, :, None, None, :]
            sums = torch.cat((sums[:, :span], tail), 1)
            span *= 2
        mask_sums, value_sums = sums.chunk(2, 2)
        mass, cos, sin = mask_sums.unbind(3)
        total, xc, xs = value_sums.unbind(3)
        denom = mass.clamp_min(1e-12)
        mu = total / denom
        cells = torch.stack(
            (2 * (xc - mu * cos) / denom, 2 * (xs - mu * sin) / denom, mu), -1
        )
        return cells, mass > 1e-12, ends
