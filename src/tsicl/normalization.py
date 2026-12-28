"""Fit reversible target transforms on history and normalize available covariate values."""

from dataclasses import dataclass

import torch

# The Perceiver uses unit scale for nearly constant channels.
CONSTANT_STD_TOL = 1e-6


def _observed_mean(x: torch.Tensor, count: torch.Tensor, dim: int) -> torch.Tensor:
    """Avoid batch-dependent rounding that makes a flat series look variable."""
    # Inputs have already been zeroed at missing positions. MPS lacks FP64.
    dtype = torch.float32 if x.device.type == "mps" else torch.float64
    return (x.sum(dim=dim, keepdim=True, dtype=dtype) / count).to(x.dtype)


@dataclass(frozen=True)
class Standardizer:
    """Per-series statistics. Missing values stay missing and flat channels use unit scale."""

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit_with_stats(
        cls, x: torch.Tensor, dim: int = 1, *, eps: float = 0.0
    ) -> tuple["Standardizer", torch.Tensor, torch.Tensor]:
        """Fit mean/std in one mask pass and also return `(has_obs, varies)`."""
        obs = torch.isfinite(x)
        count = obs.sum(dim=dim, keepdim=True)
        denom = count.clamp_min(1).to(x.dtype)
        mean = _observed_mean(torch.where(obs, x, 0.0), denom, dim)
        dx = torch.where(obs, x - mean, 0.0)
        variance = dx.square().sum(dim=dim, keepdim=True) / denom
        std_raw = variance.sqrt()
        scale = std_raw + eps
        scaler = cls(mean, torch.where(scale < CONSTANT_STD_TOL, 1.0, scale))
        return scaler, count > 0, std_raw >= CONSTANT_STD_TOL

    @classmethod
    def fit(cls, x: torch.Tensor, dim: int = 1, *, eps: float = 0.0) -> "Standardizer":
        return cls.fit_with_stats(x, dim=dim, eps=eps)[0]

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean


class LinearDetrender:
    """Conditional least-squares linear detrender fitted on `(X, coords)` (TimesFM-3 style).

    Fits an OLS slope on the observed context of each series in FP32 and removes it only when
    the residual standard deviation drops below `threshold * original_std` (i.e. the linear trend
    explains more than `1 - threshold**2` of the context variance; 75% at `threshold=0.5`).
    Only the slope is removed; the level is handled by the subsequent `Standardizer`.
    """

    def __init__(self, threshold: float = 0.5, min_points: int = 12) -> None:
        self.threshold = threshold
        self.min_points = min_points
        self.slope = torch.empty((1,))
        self.t_mean = torch.empty((1,))
        self.applied = torch.empty((1,), dtype=torch.bool)
        self.r2 = torch.empty((1,))
        self.norm_slope = torch.empty((1,))

    def _fit_centered(
        self, X: torch.Tensor, coords: torch.Tensor, *, valid: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if valid is None:
            valid = torch.isfinite(X)
        n = valid.sum(dim=1, keepdim=True).float()
        count = n.clamp_min(1.0)

        x = torch.where(valid, X, 0.0).float()
        t = torch.where(valid, coords, 0.0).float()
        t_mean = t.sum(dim=1, keepdim=True) / count
        x_mean = _observed_mean(x, count, 1)
        dt = torch.where(valid, t - t_mean, 0.0)
        dx = torch.where(valid, x - x_mean, 0.0)

        s_tt = dt.square().sum(dim=1, keepdim=True)
        s_xx = dx.square().sum(dim=1, keepdim=True)
        s_tx = (dt * dx).sum(dim=1, keepdim=True)

        slope = torch.where(s_tt > 0, s_tx / s_tt.clamp_min(1e-30), 0.0)
        enough = n >= self.min_points
        r2 = torch.where(
            enough & (s_xx > 0),
            (slope * s_tx / s_xx.clamp_min(1e-30)).clamp(0.0, 1.0),
            0.0,
        )
        # Equivalent to sqrt(var_res) < threshold * sqrt(var_x) without sqrt or /count.
        # Strict inequality prevents detrending constants; min_points prevents spurious fits on tiny n.
        applied = (slope * s_tx > (1.0 - self.threshold**2) * s_xx) & enough
        self.slope = torch.where(applied, slope, 0.0)
        self.t_mean = t_mean
        self.applied = applied
        self.r2 = r2
        std_t = (s_tt / count).sqrt()
        std_x = (s_xx / count).sqrt().clamp_min(CONSTANT_STD_TOL)
        self.norm_slope = torch.where(applied, slope * std_t / std_x, 0.0)
        return valid, count, x_mean, dx, dt

    def fit(self, X: torch.Tensor, coords: torch.Tensor, *, valid: torch.Tensor | None = None) -> None:
        """Fit per-series slopes on context values `X` and timestamps `coords` `(B, T, 1)`."""
        self._fit_centered(X, coords, valid=valid)

    def fit_and_standardize(
        self, X: torch.Tensor, coords: torch.Tensor, *, valid: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, Standardizer]:
        """Fit detrender + Standardizer jointly, reusing centered `(dx, dt)` and `x_mean`."""
        valid, count, x_mean, dx, dt = self._fit_centered(X, coords, valid=valid)
        res = dx - self.slope * dt
        scale = (res.square().sum(dim=1, keepdim=True) / count).sqrt()
        std = torch.where(scale < CONSTANT_STD_TOL, 1.0, scale)
        scaler = Standardizer(x_mean, std)
        normalized = torch.where(valid, res / std, X.float()).to(X.dtype)
        return normalized, scaler

    def _trend(self, coords: torch.Tensor) -> torch.Tensor:
        return self.slope * (coords.float() - self.t_mean)

    def transform(self, X: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return (X - self._trend(coords)).to(X.dtype)

    def inv_transform(self, X: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Add back the extrapolated linear trend to predictions `X` of shape `(B, T, Q)`."""
        return (X + self._trend(coords)).to(X.dtype)
