"""Fit reversible target transforms on history and normalize available covariate values."""

import torch

# The Perceiver uses unit scale for nearly constant channels.
CONSTANT_STD_TOL = 1e-6


def _nan_moments(x: torch.Tensor, dim: int | tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    mean = x.nanmean(dim=dim, keepdim=True)
    variance = (x - mean).square().nanmean(dim=dim, keepdim=True)
    return torch.nan_to_num(mean, nan=0.0), variance


def znorm_nan(
    x: torch.Tensor,
    min_std: float | None = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Z-normalize covariates `(B, C, T, 1)` along time (`dim=-2`), ignoring `NaN`s."""
    mean, var = _nan_moments(x, dim=-2)
    std = torch.sqrt(torch.nan_to_num(var, nan=0.0)) + eps
    if min_std is not None:
        std = torch.where(std < min_std, torch.ones_like(std), std)
    return (x - mean) / std


class CustomStandardScaler:
    """NaN-aware per-series z-normalization along `dim`, with optional constant-series guard."""

    def __init__(
        self,
        dim: int | tuple[int, ...] = 1,
        epsilon: float = 1e-5,
        min_std: float | None = None,
    ) -> None:
        self.mean = torch.empty((1,))
        self.std = torch.empty((1,))
        self.dim = dim
        self.epsilon = epsilon
        self.min_std = min_std

    def fit(self, X: torch.Tensor) -> None:
        self.mean, variance = _nan_moments(X, self.dim)
        scale = torch.nan_to_num(variance.sqrt(), nan=1.0)
        if self.min_std is not None:
            self.std = torch.where(scale < self.min_std, 1.0, scale)
        else:
            self.std = torch.where(scale == 0, self.epsilon, scale)

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self.mean) / self.std

    def inv_transform(self, X: torch.Tensor) -> torch.Tensor:
        return X * self.std + self.mean


class LinearDetrender:
    """Conditional least-squares linear detrender fitted on `(X, coords)` (TimesFM-3 style).

    Fits an OLS slope on the observed context of each series in FP32 and removes it only when
    the residual standard deviation drops below `threshold * original_std` (i.e. the linear trend
    explains more than `1 - threshold**2` of the context variance; 75% at `threshold=0.5`).
    Only the slope is removed; the level is handled by the subsequent `CustomStandardScaler`.
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.slope = torch.empty((1,))
        self.t_mean = torch.empty((1,))

    def fit(self, X: torch.Tensor, coords: torch.Tensor) -> None:
        """Fit per-series slopes on context values `X` and timestamps `coords` `(B, T, 1)`."""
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
