"""Kernel ridge classifier with exact leave-one-out regularization selection.

A single eigendecomposition of the training Gram matrix evaluates exact LOO predictions
across the full `ALPHAS` grid (equivalent to `RidgeClassifierCV`) and selects the
regularization `alpha` minimizing LOO squared error on one-vs-rest targets in `{-1, +1}`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Regularization grid for normalized kernels (diagonal ~ 1 per block):
ALPHAS = np.logspace(-6, 8, 29)
# Guard against 0 / 0 LOO residuals when the fit nearly interpolates the training set:
LOO_EPS = 1e-6


@dataclass
class RidgeFit:
    alpha: float
    loo_accuracy: float      # exact leave-one-out accuracy on the training set at `alpha`
    dual_coef: np.ndarray    # (n_train, n_classes): scores = K_test_train @ dual_coef + intercept
    intercept: np.ndarray    # (n_classes,)

    def decision_function(self, K_test_train: np.ndarray) -> np.ndarray:
        return K_test_train @ self.dual_coef + self.intercept


def one_vs_rest(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(y)[:, None] == classes[None, :], 1.0, -1.0)


def fit_kernel_ridge(K: np.ndarray, Y: np.ndarray, alphas=ALPHAS, eig=None) -> RidgeFit:
    """Fit kernel ridge on training kernel `K` `(n, n)` and one-vs-rest targets `Y` `(n, n_classes)`."""
    lam, U = eig if eig is not None else np.linalg.eigh(K)
    lam = np.clip(lam, 0, None)
    n = len(U)
    ym = Y.mean(0)
    UtY = U.T @ (Y - ym)
    best: tuple[float, float, np.ndarray] | None = None
    for a in sorted(alphas, reverse=True):
        f = lam / (lam + a)
        h = (U**2) @ f + 1.0 / n  # leverages (intercept adds 1 / n)
        if best is not None and (1 - h).min() < LOO_EPS:
            break  # smaller alphas are even closer to interpolation
        loo = (U @ (f[:, None] * UtY) + ym - h[:, None] * Y) / (1 - h[:, None])
        mse = float(((loo - Y) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, a, loo)
    assert best is not None
    _, a, loo = best
    return RidgeFit(
        alpha=float(a),
        loo_accuracy=float((loo.argmax(1) == Y.argmax(1)).mean()),
        dual_coef=U @ (UtY / (lam + a)[:, None]),
        intercept=ym,
    )
