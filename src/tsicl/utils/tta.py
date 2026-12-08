"""Model-free test-time adaptation (TTA): presets, domain post-processing, and categorical encoding.

Presets (`none`, `lite`, `all`) control:
- `cat_encoding`: smoothed target encoding of categorical covariates (`target_encode` / `target_mean`).
- `sign_flip`: averages predictions with negated inputs: `y_q = (F_q(x) - F_{1-q}(-x)) / 2` (2x compute).
- `sort_quantiles`: enforces non-crossing quantiles per timestep via ascending sort.
- `clip_nonneg`: clamps predictions at `0` for series whose observed context has no negative values.
- `round_int`: rounds predictions to the nearest integer for series whose observed context is integer-valued.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import torch

KEYS = ("cat_encoding", "sign_flip", "sort_quantiles", "clip_nonneg", "round_int")
OFF = dict.fromkeys(KEYS, False)
ALL = dict.fromkeys(KEYS, True)
LITE = {**ALL, "sign_flip": False}
PRESETS = {"none": OFF, "null": OFF, "false": OFF, "all": ALL, "true": ALL, "lite": LITE}

PIPELINE_KEYS = ("clip_nonneg", "round_int", "sign_flip", "sort_quantiles")


def pipeline_options(tta: str | None, *options: bool | None) -> tuple[bool, bool, bool, bool]:
    """Resolve `(clip_nonnegative, integer_round, sign_flip, sort_quantiles)` from preset + overrides."""
    name = "none" if tta is None else str(tta).lower()
    if name not in PRESETS:
        raise ValueError(f"tta={tta!r}: expected one of {sorted(PRESETS)} or None")
    preset = PRESETS[name]
    resolved = [bool(preset[k]) if o is None else bool(o) for k, o in zip(PIPELINE_KEYS, options)]
    return resolved[0], resolved[1], resolved[2], resolved[3]


def read(get: Callable[[str, object], object]) -> dict[str, bool]:
    """Read TTA flags from a config getter (`tta` preset plus individual `tta_<key>` overrides)."""
    preset = str(get("tta", "lite") or "none").lower()
    if preset not in PRESETS:
        raise ValueError(f"tta should be none, all or lite, received {preset!r}")
    opts = dict(PRESETS[preset])
    for k in KEYS:
        v = get(f"tta_{k}", None)
        if v is not None and str(v).lower() not in ("null", "none", ""):
            opts[k] = str(v).lower() in ("1", "true", "yes", "on")
    return opts


def compute_domain_flags(series_c: torch.Tensor) -> dict[str, torch.Tensor]:
    """Detect per-series non-negativity and integer-valuedness from observed context `(B, T, 1)`."""
    observed = torch.isfinite(series_c)
    has_obs = observed.any(dim=-2)  # (B, 1)
    return {
        "nonnegative": has_obs & ~(observed & (series_c < 0)).any(dim=-2),
        "integers": has_obs & ~(observed & (series_c != series_c.round())).any(dim=-2),
    }


def apply_domain_postprocess(
    quantiles: torch.Tensor,
    flags: dict[str, torch.Tensor],
    clip_nonnegative: bool,
    integer_round: bool,
) -> torch.Tensor:
    """Apply `clip_nonnegative` and `integer_round` post-processing to denormalized quantiles `(B, T, Q)`."""
    if clip_nonnegative:
        quantiles = torch.where(flags["nonnegative"][..., None], quantiles.clamp_min(0), quantiles)
    if integer_round:
        quantiles = torch.where(flags["integers"][..., None], quantiles.round(), quantiles)
    return quantiles


def target_encode(
    z_ctx,
    cats_ctx,
    cats_future=None,
    lam: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Smoothed target encoding of one categorical covariate over the context.

    `e(c) = (lam * mu + sum_{t in I_c} z_t) / (lam + |I_c|)`; unseen future categories receive `mu`.
    """
    z = np.asarray(z_ctx, dtype=np.float64)
    ok = np.isfinite(z)
    mu = float(z[ok].mean()) if ok.any() else 0.0
    keys = np.asarray(cats_ctx).astype(str)
    uniq, inv = np.unique(keys, return_inverse=True)
    s = np.bincount(inv, weights=np.where(ok, z, 0.0), minlength=len(uniq))
    n = np.bincount(inv, weights=ok.astype(np.float64), minlength=len(uniq))
    enc = (lam * mu + s) / (lam + n)
    past = enc[inv].astype(np.float32)
    if cats_future is None:
        return past, None
    table = dict(zip(uniq.tolist(), enc.tolist()))
    fut = np.array([table.get(k, mu) for k in np.asarray(cats_future).astype(str)], dtype=np.float32)
    return past, fut


def target_mean(target_tv: np.ndarray) -> np.ndarray:
    """Compute per-timestep mean across variates `(T, V) -> (T,)` ignoring `NaN`s."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.asarray(target_tv, dtype=np.float64), axis=1)
