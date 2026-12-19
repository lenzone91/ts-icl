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


def normalize_covariates(covars: torch.Tensor, history_length: int) -> torch.Tensor:
    """Use history alone; future-only channels keep their raw scale before asinh compression."""
    history = covars[:, :, :history_length]
    stats = Standardizer.fit(history, dim=2, eps=1e-7)
    has_past = torch.isfinite(history).any(dim=2, keepdim=True)
    return torch.where(has_past, stats.normalize(covars), covars)
