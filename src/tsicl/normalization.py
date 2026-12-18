"""Fit reversible target transforms on history and normalize available covariate values."""

from dataclasses import dataclass

import torch

# The Perceiver uses unit scale for nearly constant channels.
CONSTANT_STD_TOL = 1e-6


@dataclass(frozen=True)
class Standardizer:
    """Per-series statistics. Missing values stay missing and flat channels use unit scale."""

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, x: torch.Tensor, dim: int = 1, *, eps: float = 0.0) -> "Standardizer":
        mean = x.nanmean(dim=dim, keepdim=True)
        variance = (x - mean).square().nanmean(dim=dim, keepdim=True)
        scale = torch.nan_to_num(variance.sqrt(), nan=0.0) + eps
        return cls(
            torch.nan_to_num(mean, nan=0.0),
            torch.where(scale < CONSTANT_STD_TOL, 1.0, scale),
        )

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean


def ols_trend(x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return OLS slope and R² on paired finite points, each shaped (B, 1, 1)."""
    valid = torch.isfinite(x) & torch.isfinite(t)
    t_v = t.where(valid, torch.nan)
    x_v = x.where(valid, torch.nan)
    dt = t_v - t_v.nanmean(dim=1, keepdim=True)
    dx = x_v - x_v.nanmean(dim=1, keepdim=True)
    var_t = dt.square().nanmean(dim=1, keepdim=True)
    cov = (dt * dx).nanmean(dim=1, keepdim=True)
    var_x = dx.square().nanmean(dim=1, keepdim=True)
    slope = torch.where(var_t > 1e-12, cov / var_t.clamp_min(1e-12), 0.0)
    r2 = torch.where(var_x > 0, slope * cov / var_x, 0.0)
    return slope, r2.clamp(0.0, 1.0)


def normalize_covariates(covars: torch.Tensor, history_length: int) -> torch.Tensor:
    """Standardize covariates using past stats, falling back to future stats for varying future-only channels."""
    # Future scenarios must never change historical keys, even through scaling.
    history = covars[:, :, :history_length]
    stats = Standardizer.fit(history, dim=2, eps=1e-7)
    if covars.size(2) > history_length:
        has_past = torch.isfinite(history).any(dim=2, keepdim=True)
        scenario = covars[:, :, history_length:]
        future = Standardizer.fit(scenario, dim=2, eps=1e-7)
        # Centering a single observation or a constant scenario would erase its level.
        low = scenario.nan_to_num(nan=torch.inf).amin(dim=2, keepdim=True)
        high = scenario.nan_to_num(nan=-torch.inf).amax(dim=2, keepdim=True)
        use_future = ~has_past & (high > low)
        stats = Standardizer(
            torch.where(use_future, future.mean, stats.mean),
            torch.where(use_future, future.std, stats.std),
        )
    return stats.normalize(covars)


class LinearDetrender:
    """Conditional least-squares linear detrender fitted on `(X, coords)` (TimesFM-3 style).

    Fits an OLS slope on the observed context of each series in FP32 and removes it only when
    the residual standard deviation drops below `threshold * original_std` (i.e. the linear trend
    explains more than `1 - threshold**2` of the context variance; 75% at `threshold=0.5`).
    Only the slope is removed; the level is handled by the subsequent `Standardizer`.
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.slope = torch.empty((1,))
        self.t_mean = torch.empty((1,))

    def fit(self, X: torch.Tensor, coords: torch.Tensor, *, valid: torch.Tensor | None = None) -> None:
        """Fit per-series slopes on context values `X` and timestamps `coords` `(B, T, 1)`."""
        if valid is None:
            valid = torch.isfinite(X)
        n = valid.sum(dim=1, keepdim=True).float()
        count = n.clamp_min(1.0)

        x = torch.where(valid, X, 0.0).float()
        t = torch.where(valid, coords, 0.0).float()
        t_mean = t.sum(dim=1, keepdim=True) / count
        x_mean = x.sum(dim=1, keepdim=True) / count
        dt = torch.where(valid, t - t_mean, 0.0)
        dx = torch.where(valid, x - x_mean, 0.0)

        var_t = dt.square().sum(dim=1, keepdim=True) / count
        var_x = dx.square().sum(dim=1, keepdim=True) / count
        cov = (dt * dx).sum(dim=1, keepdim=True) / count

        slope = torch.where(var_t > 0, cov / var_t.clamp_min(1e-30), 0.0)
        var_res = (var_x - slope * cov).clamp_min(0.0)

        # Strict inequality guarantees constant contexts (var_x == 0) are never detrended.
        applied = (var_res.sqrt() < self.threshold * var_x.sqrt()) & (n >= 2)
        self.slope = torch.where(applied, slope, 0.0)
        self.t_mean = t_mean

    def _trend(self, coords: torch.Tensor) -> torch.Tensor:
        return self.slope * (coords.float() - self.t_mean)

    def transform(self, X: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return (X - self._trend(coords)).to(X.dtype)

    def inv_transform(self, X: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Add back the extrapolated linear trend to predictions `X` of shape `(B, T, Q)`."""
        return (X + self._trend(coords)).to(X.dtype)
