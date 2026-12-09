"""Input handling for TS-ICL classification: univariate/multivariate collections, NaN cleaning, length pooling."""

from __future__ import annotations

import numpy as np


def clean(x) -> np.ndarray:
    """Clean a 1-D series: strip leading/trailing NaNs and linearly interpolate interior NaNs."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros(8)
    x = x[np.argmax(ok) : len(x) - np.argmax(ok[::-1])]
    ok = np.isfinite(x)
    if not ok.all():
        t = np.arange(len(x))
        x = np.interp(t, t[ok], x[ok])
    return x


def interpolate_nan(X: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs along time for each `(series, channel)` of `(n, C, T)`; empty channels become 0."""
    X = np.array(X, dtype=np.float32, copy=True)
    if np.isfinite(X).all():
        return X
    t = np.arange(X.shape[-1])
    for i, c in zip(*np.where(~np.isfinite(X).all(-1))):
        v = X[i, c]
        ok = np.isfinite(v)
        X[i, c] = np.interp(t, t[ok], v[ok]) if ok.any() else 0.0
    return X


def to_collection(X):
    """Normalize classifier inputs into `("uni", list[1D array])` or `("multi", (n, C, T) float32 array)`."""
    if isinstance(X, np.ndarray) and X.dtype != object:
        if X.ndim == 2:
            return "uni", [x for x in X]
        if X.ndim == 3:
            return ("uni", [x[0] for x in X]) if X.shape[1] == 1 else ("multi", interpolate_nan(X))
        raise ValueError(f"Expected a (n, T) or (n, C, T) array, got shape {X.shape}.")
    X = list(X)
    shapes = {np.shape(x) for x in X}
    if all(np.ndim(x) == 1 or (np.ndim(x) == 2 and np.shape(x)[0] == 1) for x in X):
        return "uni", [np.asarray(x, dtype=np.float64).reshape(-1) for x in X]
    if all(np.ndim(x) == 2 for x in X) and len(shapes) == 1:
        return "multi", interpolate_nan(np.stack(X))
    raise ValueError("Multivariate series must all have the same (C, T) shape.")


def fixed_length(X: list, L: int | None = None) -> np.ndarray:
    """Clean univariate series and edge-pad or truncate to one shared length `(n, L)` float32 (for MiniRocket)."""
    C = [clean(x) for x in X]
    L = L or max(map(len, C))
    return np.stack([np.pad(c[:L], (0, max(0, L - len(c))), mode="edge") for c in C]).astype(np.float32)


def pool_time(X: np.ndarray, max_len: int) -> np.ndarray:
    """Average-pool the time axis so its length is at most `max_len`."""
    T = X.shape[-1]
    f = -(-T // max_len)
    if f <= 1:
        return X
    T2 = T // f
    return X[..., : T2 * f].reshape(*X.shape[:-1], T2, f).mean(-1)


def pad_min_length(X: np.ndarray, n: int = 9) -> np.ndarray:
    """Edge-pad the time axis up to at least `n` steps (MiniRocket requires >= 9)."""
    if X.shape[-1] >= n:
        return X
    return np.concatenate([X, np.repeat(X[..., -1:], n - X.shape[-1], -1)], -1)


def covariate_channels(X: np.ndarray, c: int, max_cov: int) -> list[int]:
    """Select up to `max_cov` other channels most correlated (`|Pearson|`) with channel `c` on `(n, C, T)` `X`."""
    others = [k for k in range(X.shape[1]) if k != c]
    if len(others) <= max_cov:
        return others
    Z = X.transpose(1, 0, 2).reshape(X.shape[1], -1).astype(np.float64)
    Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-12)
    r = np.abs(Z[others] @ Z[c]) / Z.shape[1]
    return sorted(others[i] for i in np.argsort(-r)[:max_cov])
