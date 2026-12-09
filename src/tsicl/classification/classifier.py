"""Time series classifier on the frozen TS-ICL V2 imputer: kernel ridge on standardized feature blocks.

Every block (`G`, `P`, `A`, `LAST`, `MiniRocket`) is standardized on the training set and divided
by `sqrt(dim)` so its linear kernel has a diagonal near 1; for multivariate series, a block's kernel
is the mean of its per-channel kernels. Three modes are supported:

- `'last'`: last layer's context mean alone (`LAST`)
- `'combined'`: dimension-weighted kernel mix `TS = (dG * G + dP * P + a_weight * dA * A) / Z`
- `'auto'`: `C = (TS + MiniRocket) / 2`, unless a single block (`G`, `P`, `A`, `M`, `TS`) beats `C`
  in exact training LOO accuracy by at least `max(3 series, 5% of train)` (requires optional `aeon`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from .data import fixed_length, pad_min_length, to_collection
from .features import FeatureBlocks, FeatureCache, TSICLFeatureExtractor
from .ridge import ALPHAS, fit_kernel_ridge, one_vs_rest

if TYPE_CHECKING:
    from ..pipeline import TSICL

MODES = ("last", "combined", "auto")
NEEDS_MR = ("auto",)


class _Block:
    """Standardized feature block keeping training statistics and scaled train features for linear kernels."""

    def __init__(self, V: np.ndarray):  # V: (n, C, d)
        V = V.astype(np.float64)
        self.mu = V.mean(0)
        sd = V.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        self.dim = V.shape[2]
        self.Z = self.scale(V)

    def scale(self, V: np.ndarray) -> np.ndarray:
        return np.nan_to_num((V.astype(np.float64) - self.mu) / self.sd) / np.sqrt(self.dim)

    def kernel(self, V: np.ndarray | None = None) -> np.ndarray:
        """Mean over channels of `Z_c @ Z_train_c.T` (train Gram matrix if `V is None`)."""
        Z = self.Z if V is None else self.scale(V)
        return np.einsum("icd,jcd->ij", Z, self.Z) / Z.shape[1]


@dataclass
class BlockKernels:
    """Per-block linear kernels standardized on training series (`train`, `test`, and per-channel `dims`)."""

    train: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    dims: dict[str, int]


def block_kernels(
    extractor: TSICLFeatureExtractor,
    X,
    train_idx,
    test_idx,
    blocks: tuple[str, ...] = ("G", "P", "A", "LAST"),
) -> BlockKernels:
    """Build `_Block` train/test kernels channel by channel via `extractor.iter_channels` (low host RAM)."""
    train_idx, test_idx = np.asarray(train_idx), np.asarray(test_idx)
    rows = np.concatenate([train_idx, test_idx])
    kind, Xc = to_collection(X)
    Xs = [Xc[i] for i in rows] if kind == "uni" else Xc[rows]
    ntr = len(train_idx)
    Ktr = {k: np.zeros((ntr, ntr)) for k in blocks}
    Kte = {k: np.zeros((len(test_idx), ntr)) for k in blocks}
    dims: dict[str, int] = {}
    nc = 0
    for _, f in extractor.iter_channels(Xs):
        nc += 1
        for k in blocks:
            V = f[k].astype(np.float64)  # (n, d)
            mu, sd = V[:ntr].mean(0), V[:ntr].std(0)
            Z = np.nan_to_num((V - mu) / np.where(sd > 0, sd, 1.0)) / np.sqrt(V.shape[1])
            Ktr[k] += Z[:ntr] @ Z[:ntr].T
            Kte[k] += Z[ntr:] @ Z[:ntr].T
            dims[k] = V.shape[1]
        del f
    return BlockKernels({k: v / nc for k, v in Ktr.items()}, {k: v / nc for k, v in Kte.items()}, dims)


class TSICLClassifier:
    """Frozen TS-ICL V2 imputer + exact-LOO kernel ridge classifier.

    Parameters
    ----------
    variant : {'auto', 'combined', 'last'}, default='auto'
        Feature kernel combination strategy. `'auto'` requires optional dependency `aeon`.
    model : TSICL, optional
        Loaded `TSICL` pipeline used when no `extractor` is passed.
    extractor : TSICLFeatureExtractor, optional
        Pre-built feature extractor (shared across classifiers to extract once).
    mode : {'cov', 'ind'}, default='cov'
        Multivariate encoding mode forwarded to `TSICLFeatureExtractor`.
    a_weight : float, default=2.0
        Weight multiplier for the PPV/max block `A` in the combined kernel `TS`.
    device : torch.device or str, optional
        Inference device for the frozen imputer.
    random_state : int, default=0
        Random seed for MiniRocket (`variant='auto'`).
    alphas : sequence of float, default=ALPHAS
        Regularization grid evaluated via exact LOO.
    margin : tuple[int, float], default=(3, 0.05)
        Minimum `(abs_series, rel_fraction)` LOO gain over `C` to select a single block in `'auto'`.
    """

    def __init__(
        self,
        variant: str = "auto",
        model: TSICL | None = None,
        extractor: TSICLFeatureExtractor | None = None,
        mode: str = "cov",
        a_weight: float = 2.0,
        device: torch.device | str | None = None,
        random_state: int = 0,
        alphas=ALPHAS,
        margin: tuple[int, float] = (3, 0.05),
    ):
        if variant not in MODES:
            raise ValueError(f"variant must be one of {MODES}, got {variant!r}")
        self.variant = variant
        self.a_weight = a_weight
        self.random_state = random_state
        self.alphas = alphas
        self.margin = margin
        if extractor is None and model is None:
            raise ValueError("Provide a loaded TSICL `model` or a TSICLFeatureExtractor `extractor`.")
        self.extractor = (
            extractor
            if extractor is not None
            else TSICLFeatureExtractor(model, device=device, mode=mode)  # type: ignore[arg-type]
        )

    def _raw(self, X) -> np.ndarray:
        """Prepare `(n, C, T)` float32 series for MiniRocket."""
        kind, Xc = to_collection(X)
        if kind == "uni":
            R = fixed_length(Xc, getattr(self, "mr_len_", None))[:, None]
        else:
            R = Xc
        return pad_min_length(R.astype(np.float32))

    def _kernels(
        self,
        F: FeatureBlocks | None,
        M: np.ndarray | None,
        train: bool,
        kernels: BlockKernels | None = None,
    ) -> dict[str, np.ndarray]:
        K: dict[str, np.ndarray] = {}
        for name, blk in self.blocks_.items():
            V = None if train else (M if name == "M" else F.blocks[name])  # type: ignore[union-attr]
            K[name] = blk.kernel(V)
        if self.from_kernels_:
            if kernels is None:
                raise ValueError("Fitted on kernels: pass test `kernels=` from the same `block_kernels` call.")
            K.update({k: (kernels.train if train else kernels.test)[k] for k in self.ts_blocks_})
        return K

    def _mix(self, K: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        d = self.dims_
        out = dict(K)
        if "G" in K:
            w = {"G": d["G"], "P": d["P"], "A": self.a_weight * d["A"]}
            out["TS"] = sum(w[k] * K[k] for k in w) / sum(w.values())  # type: ignore[assignment]
        if "M" in K and "TS" in out:
            out["C"] = (out["TS"] + K["M"]) / 2
        return out

    def fit(self, X, y, features: FeatureBlocks | None = None, kernels: BlockKernels | None = None) -> TSICLClassifier:
        """Fit scalers, optional MiniRocket, and exact-LOO kernel ridge on training series `X` and labels `y`."""
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("At least two classes are needed.")
        Y = one_vs_rest(y, self.classes_)
        self.blocks_: dict[str, _Block] = {}
        self.ts_blocks_ = ("LAST",) if self.variant == "last" else ("G", "P", "A")
        self.from_kernels_ = kernels is not None
        if self.from_kernels_:
            assert kernels is not None
            if len(kernels.train[self.ts_blocks_[0]]) != len(y):
                raise ValueError("kernels: their training series do not match X.")
            self.dims_: dict[str, int] = {k: kernels.dims[k] for k in self.ts_blocks_}
        else:
            if features is None:
                features = self.extractor.fit_transform(X)
            elif self.extractor.cov_channels_ is None:
                self.extractor.fit(X)
            for k in self.ts_blocks_:
                self.blocks_[k] = _Block(features.blocks[k])
            self.dims_ = {k: b.dim for k, b in self.blocks_.items()}

        if self.variant in NEEDS_MR:
            try:
                from aeon.transformations.collection.convolution_based import MiniRocket
            except ImportError as e:
                raise ImportError(
                    "The 'auto' variant requires MiniRocket from `aeon` "
                    "(install with `pip install 'tsicl[classification]'`, or use variant='combined' / 'last')."
                ) from e
            kind, Xc = to_collection(X)
            self.mr_len_ = max(len(x) for x in Xc) if kind == "uni" else None
            R = self._raw(X)
            self.minirocket_ = MiniRocket(random_state=self.random_state).fit(R)
            self.blocks_["M"] = _Block(np.asarray(self.minirocket_.transform(R), np.float32)[:, None])
            self.dims_["M"] = self.blocks_["M"].dim

        K = self._mix(self._kernels(None, None, train=True, kernels=kernels))

        fits = {}

        def _fit_one(k: str):
            if k not in fits:
                fits[k] = fit_kernel_ridge(K[k], Y, self.alphas)
            return fits[k]

        main = {"combined": "TS", "last": "LAST"}
        if self.variant == "auto":
            loo = {k: _fit_one(k).loo_accuracy for k in ("C", "G", "P", "A", "M", "TS")}
            best = max(loo, key=loo.__getitem__)
            n = len(y)
            gain = (loo[best] - loo["C"]) * n
            self.pick_ = best if gain >= max(self.margin[0], self.margin[1] * n) - 1e-9 else "C"
            self.loo_accuracies_ = loo
        else:
            self.pick_ = main[self.variant]
        self.ridge_ = _fit_one(self.pick_)
        return self

    def decision_function(
        self,
        X,
        features: FeatureBlocks | None = None,
        kernels: BlockKernels | None = None,
    ) -> np.ndarray:
        """Compute `(n_test, n_classes)` ridge decision scores."""
        F = None
        if not self.from_kernels_:
            F = features if features is not None else self.extractor.transform(X)
        elif kernels is not None and len(kernels.test[self.ts_blocks_[0]]) != len(X):
            raise ValueError("kernels: their test series do not match X.")
        M = None
        if "M" in self.blocks_:
            M = np.asarray(self.minirocket_.transform(self._raw(X)), np.float32)[:, None]
        K = self._mix(self._kernels(F, M, train=False, kernels=kernels))
        return self.ridge_.decision_function(K[self.pick_])

    def predict(self, X, features: FeatureBlocks | None = None, kernels: BlockKernels | None = None) -> np.ndarray:
        return self.classes_[self.decision_function(X, features, kernels).argmax(1)]

    def score(self, X, y, features: FeatureBlocks | None = None, kernels: BlockKernels | None = None) -> float:
        return float((self.predict(X, features, kernels) == np.asarray(y)).mean())


# Feature values per series and channel for hidden dim D: G (4D), P (32D), A (26D), LAST (D)
VALUES_PER_DIM = 4 + 32 + 26 + 1


def memory_estimate_gb(n_series: int, n_channels: int, hidden: int = 512) -> float:
    """Rough host-memory estimate (GB) for float32 features + float64 standardized copy."""
    return n_series * n_channels * VALUES_PER_DIM * hidden * (4 + 8) / 1e9


def classify(
    model: TSICL,
    train_inputs,
    train_labels,
    test_inputs,
    variant: str | list[str] = "auto",
    multivariate: str = "cov",
    max_cov: int = 24,
    max_len: int | None = None,
    device: torch.device | str | None = None,
    random_state: int = 0,
    cache_gb: float | None = 4.0,
    stream_above_gb: float | None = 8.0,
) -> dict:
    """Run one shared feature extraction (or streamed kernels) and evaluate one or more classifier variants."""
    variants = [variant] if isinstance(variant, str) else list(variant)
    for v in variants:
        if v not in MODES:
            raise ValueError(f"variant must be one of {MODES}, got {v!r}")
    y = np.asarray(train_labels)
    kind_tr, Xtr = to_collection(train_inputs)
    kind_te, Xte = to_collection(test_inputs)
    if kind_tr != kind_te:
        raise ValueError(f"train series are {kind_tr}variate, test series are {kind_te}variate.")
    if len(Xtr) != len(y):
        raise ValueError(f"{len(Xtr)} train series but {len(y)} labels.")
    if kind_tr == "uni":
        X = Xtr + Xte
    else:
        if Xtr.shape[1:] != Xte.shape[1:]:
            raise ValueError(f"train series {Xtr.shape[1:]} and test series {Xte.shape[1:]} differ in shape.")
        X = np.concatenate([Xtr, Xte])
    itr, ite = np.arange(len(Xtr)), len(Xtr) + np.arange(len(Xte))

    n_channels = 1 if kind_tr == "uni" else X.shape[1]
    stream = (
        kind_tr == "multi"
        and stream_above_gb is not None
        and memory_estimate_gb(len(X), n_channels) > stream_above_gb
    )
    cache = None
    if cache_gb and not stream:
        cache = model._feature_cache
        if cache is None:
            cache = model._feature_cache = FeatureCache(cache_gb)
        cache.max_bytes = int(cache_gb * 2**30)

    extractor = TSICLFeatureExtractor(
        model,
        device=device,
        mode=multivariate,
        max_cov=max_cov,
        max_len=max_len,
        cache=cache,
    )
    extractor.fit(Xtr)
    if stream:
        kernels, features = block_kernels(extractor, X, itr, ite), None
    else:
        kernels, features = None, extractor.transform(X)

    out = {}
    for v in variants:
        clf = TSICLClassifier(v, extractor=extractor, random_state=random_state)
        if stream:
            clf.fit(Xtr, y, kernels=kernels)
            scores = clf.decision_function(Xte, kernels=kernels)
        else:
            assert features is not None
            clf.fit(Xtr, y, features=features[itr])
            scores = clf.decision_function(Xte, features=features[ite])
        info = {
            "pick": clf.pick_,
            "loo_accuracies": getattr(clf, "loo_accuracies_", None),
            "streamed": stream,
            "cached": extractor.cache_hits_ / max(1, extractor.cache_lookups_) if cache is not None else 0.0,
            "cov_channels": extractor.cov_channels_,
        }
        out[v] = (clf.classes_[scores.argmax(1)], scores, info)
    return out
