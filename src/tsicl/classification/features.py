"""Frozen TS-ICL V2 imputer -> pooled multi-layer feature blocks (`G`, `P`, `A`, `LAST`).

Each channel of each series passes through `TSICL.impute` inside `TSICL._feature_mode`
(linear detrending off, single query token for univariate imputation, full context outputs
retained on block 12 and the output head). Forward hooks pool the context tokens on the
device as they are computed without storing full token grids:

- `G`: context mean at 4 depths (`b3`, `b6`, `b9`, `final`), `4 x D`
- `P`: 8 context segment means at the same 4 depths, `4 x 8 x D`
- `A`: share of positive activations (PPV) and max across all 13 depths (`b1..b12`, `final`), `13 x 2 x D`
- `LAST`: context mean at `final` alone, `D`
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from .data import clean, covariate_channels, pool_time, to_collection

if TYPE_CHECKING:
    from ..pipeline import TSICL

L4 = ("b3", "b6", "b9", "final")
ALL = tuple(f"b{i}" for i in range(1, 13)) + ("final",)
BLOCKS = ("G", "P", "A", "LAST")
N_SEGMENTS = 8


@dataclass
class FeatureBlocks:
    """Pooled feature blocks: `blocks[name]` has shape `(n, C, d)` float32 (`C = 1` for univariate)."""

    blocks: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(next(iter(self.blocks.values())))

    def __getitem__(self, idx) -> FeatureBlocks:
        return FeatureBlocks({k: v[idx] for k, v in self.blocks.items()})


class FeatureCache:
    """LRU host-memory cache of per-series features keyed by a hash of the model's exact inputs."""

    def __init__(self, max_gb: float = 4.0):
        self.max_bytes = int(max_gb * 2**30)
        self.nbytes = 0
        self._items: OrderedDict = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    @staticmethod
    def key(prefix: tuple, target: np.ndarray, cov: np.ndarray | None) -> tuple:
        h = hashlib.sha1(np.ascontiguousarray(target).tobytes())
        if cov is not None:
            h.update(np.ascontiguousarray(cov).tobytes())
        return prefix + (target.shape, None if cov is None else cov.shape, h.hexdigest())

    def get(self, key: tuple) -> dict | None:
        f = self._items.get(key)
        if f is not None:
            self._items.move_to_end(key)
        return f

    def put(self, key: tuple, features: dict) -> None:
        if key in self._items:
            return
        size = sum(v.nbytes for v in features.values())
        if size > self.max_bytes:
            return
        self._items[key] = features
        self.nbytes += size
        while self.nbytes > self.max_bytes:
            _, old = self._items.popitem(last=False)
            self.nbytes -= sum(v.nbytes for v in old.values())

    def clear(self) -> None:
        self._items.clear()
        self.nbytes = 0


def _segment_means(c: torch.Tensor, k: int = N_SEGMENTS) -> torch.Tensor:
    """Pool `(n, T, D)` context tokens into `k` consecutive segment means `(n, k * D)`."""
    t = c.shape[1]
    e = np.linspace(0, t, k + 1).round().astype(int)
    return torch.cat([c[:, min(a, t - 1) : max(b, min(a, t - 1) + 1)].mean(1) for a, b in zip(e[:-1], e[1:])], 1)


class _HookPool:
    """Pool context tokens on the fly via forward hooks on the V2 imputer's 12 ICL blocks + decoder."""

    def __init__(self, model: TSICL):
        imp = model.imputer
        try:
            self.blocks, self.decoder = imp.tf_icl.tf_icl.blocks, imp.tf_icl.decoder
        except AttributeError as e:
            raise RuntimeError(f"Unexpected TS-ICL model layout ({e}): requires TS-ICL V2 imputer.") from e
        if len(self.blocks) != len(ALL) - 1:
            raise RuntimeError(f"Expected {len(ALL) - 1} ICL blocks, found {len(self.blocks)}.")
        self.rows = 1     # rows per series in blocks b1..b11 (`1 + num_covariates`); b12 & decoder run on row 0 only
        self.length = 0   # context tokens per series
        self.out: dict[str, list[torch.Tensor]] = {}

    def _pool(self, name: str, Z: torch.Tensor, slice_target_row: bool) -> None:
        Z = Z.detach().float()
        if slice_target_row and self.rows > 1:
            Z = Z[0 :: self.rows]  # target row 0 out of `(batch * (1 + covariates), tokens, D)`
        c = Z[:, : self.length]    # context tokens only
        f = {"ppv": (c > 0).float().mean(1), "max": c.max(1).values}
        if name in L4:
            f["m1"] = c.mean(1)
            f["m8"] = _segment_means(c)
        for k, v in f.items():
            self.out.setdefault(f"{name}_{k}", []).append(v.cpu())

    @contextmanager
    def attached(self) -> Generator[_HookPool, None, None]:
        last_idx = len(self.blocks) - 1
        handles = [
            b.register_forward_hook(
                lambda _md, _a, o, n=f"b{i + 1}", is_last=(i == last_idx): self._pool(
                    n, o[0] if isinstance(o, tuple) else o, slice_target_row=not is_last
                )
            )
            for i, b in enumerate(self.blocks)
        ]
        handles.append(
            self.decoder.register_forward_pre_hook(
                lambda _md, a: self._pool("final", a[0], slice_target_row=False)
            )
        )
        try:
            yield self
        finally:
            for h in handles:
                h.remove()


class TSICLFeatureExtractor:
    """Frozen TS-ICL V2 imputer used as a multi-depth feature extractor.

    Parameters
    ----------
    model : TSICL
        Loaded TS-ICL pipeline whose imputer encodes the series.
    device : torch.device or str, optional
        Inference device (`None` keeps `model.device`).
    mode : {'cov', 'ind'}, default='cov'
        Multivariate encoding mode: `'cov'` passes up to `max_cov` most-correlated channels as
        covariates for each target channel; `'ind'` encodes each channel independently.
    max_cov : int, default=24
        Maximum number of covariate channels per target channel in `'cov'` mode.
    max_len : int, optional
        Longer series are average-pooled in time to at most `max_len` steps (defaults to
        `model.max_context_length`).
    tokens : int, default=2**19
        Target tokens per batch for batch-size sizing.
    cache : FeatureCache, optional
        Optional LRU cache to avoid re-extracting identical `(target, covariates)` inputs.
    """

    def __init__(
        self,
        model: TSICL,
        device: str | torch.device | None = None,
        mode: str = "cov",
        max_cov: int = 24,
        max_len: int | None = None,
        tokens: int = 1 << 19,
        cache: FeatureCache | None = None,
    ):
        if mode not in ("cov", "ind"):
            raise ValueError(f"mode must be 'cov' or 'ind', got {mode!r}")
        self.model = model
        self.mode = mode
        self.max_cov = max_cov
        self.tokens = tokens
        self.device = model._resolve_device(device) if device is not None else model.device
        self.max_len_ = int(max_len or getattr(model, "max_context_length", 8192))
        self.cov_channels_: list[list[int]] | None = None
        self.cache = cache
        self.cache_hits_ = 0
        self.cache_lookups_ = 0

    def _precision_tag(self) -> str:
        if self.device.type == "cuda" and getattr(self.model.imputer.encoder, "_bf16_supported", False):
            return "bf16"
        return "fp32"

    @torch.no_grad()
    def _channel(self, G: np.ndarray, cov: np.ndarray | None) -> dict[str, np.ndarray]:
        """Extract pooled blocks for target channel `G` `(n, T)` and optional `cov` `(n, T, k)`."""
        T = G.shape[1]
        pool = _HookPool(self.model)
        pool.rows = 1 + (0 if cov is None else cov.shape[2])
        pool.length = T
        k = pool.rows
        bs = int(max(1, min(512, self.tokens // ((T + 1 if cov is None else 2 * T) * k))))
        with pool.attached(), self.model._feature_mode(query_last_only=cov is None, device=self.device):
            for s in range(0, len(G), bs * 8):
                self.model.impute(
                    inputs=torch.from_numpy(G[s : s + bs * 8]),
                    covars=None if cov is None else torch.from_numpy(cov[s : s + bs * 8]),
                    batch_size=bs,
                    tta=None,
                )
        o = {name: torch.cat(chunks).numpy() for name, chunks in pool.out.items()}
        return {
            "G": np.concatenate([o[f"{d}_m1"] for d in L4], 1),
            "P": np.concatenate([o[f"{d}_m8"] for d in L4], 1),
            "A": np.concatenate([o[f"{d}_{stat}"] for d in ALL for stat in ("ppv", "max")], 1),
            "LAST": o["final_m1"],
        }

    def _channel_cached(self, G: np.ndarray, cov: np.ndarray | None) -> dict[str, np.ndarray]:
        """Run `_channel` through `self.cache`, extracting only uncached series."""
        if self.cache is None:
            return self._channel(G, cov)
        prefix = (self._precision_tag(), self.device.type)
        keys = [FeatureCache.key(prefix, G[i], None if cov is None else cov[i]) for i in range(len(G))]
        found = [self.cache.get(k) for k in keys]
        miss = [i for i, f in enumerate(found) if f is None]
        self.cache_lookups_ += len(G)
        self.cache_hits_ += len(G) - len(miss)
        if miss:
            new = self._channel(
                np.ascontiguousarray(G[miss]),
                None if cov is None else np.ascontiguousarray(cov[miss]),
            )
            for j, i in enumerate(miss):
                found[i] = {k: v[j].copy() for k, v in new.items()}
                self.cache.put(keys[i], found[i])  # type: ignore[arg-type]
        return {k: np.stack([f[k] for f in found]) for k in found[0]}  # type: ignore[index]

    def fit(self, X) -> TSICLFeatureExtractor:
        """Select per-channel covariates on training series (`mode='cov'`); no network weights are fitted."""
        kind, Xc = to_collection(X)
        if kind == "multi" and self.mode == "cov":
            self.cov_channels_ = [covariate_channels(Xc, c, self.max_cov) for c in range(Xc.shape[1])]
        else:
            self.cov_channels_ = None
        return self

    def transform(self, X) -> FeatureBlocks:
        """Extract `FeatureBlocks` from univariate `(n, T)` / ragged list or multivariate `(n, C, T)` inputs."""
        kind, Xc = to_collection(X)
        if kind == "uni":
            C = [clean(x) for x in Xc]
            out: dict[str, np.ndarray] = {}
            lens = np.array([len(c) for c in C])
            for L in np.unique(lens):
                idx = np.where(lens == L)[0]
                G = pool_time(np.stack([C[j] for j in idx]), self.max_len_).astype(np.float32)
                for k, v in self._channel_cached(np.ascontiguousarray(G), None).items():
                    out.setdefault(k, np.zeros((len(C), 1, v.shape[1]), np.float32))[idx, 0] = v
            return FeatureBlocks(out)
        out = {}
        n, nc = len(Xc), Xc.shape[1]
        for c, f in self.iter_channels(Xc):
            for k, v in f.items():
                out.setdefault(k, np.zeros((n, nc, v.shape[1]), np.float32))[:, c] = v
        return FeatureBlocks(out)

    def iter_channels(self, X) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Yield `(channel_idx, {block: (n, d)})` one channel at a time for bounded memory on wide multivariate data."""
        kind, Xc = to_collection(X)
        if kind == "uni":
            yield 0, {k: v[:, 0] for k, v in self.transform(Xc).blocks.items()}
            return
        Xp = np.ascontiguousarray(pool_time(Xc, self.max_len_), dtype=np.float32)
        nc = Xp.shape[1]
        cov_mode = self.mode == "cov" and nc > 1
        if cov_mode and (self.cov_channels_ is None or len(self.cov_channels_) != nc):
            raise RuntimeError("Call fit(X_train) first: covariates per channel are chosen on training series.")
        for c in range(nc):
            cov = np.ascontiguousarray(Xp[:, self.cov_channels_[c]].transpose(0, 2, 1)) if cov_mode else None  # type: ignore[index]
            yield c, self._channel_cached(np.ascontiguousarray(Xp[:, c]), cov)

    def fit_transform(self, X) -> FeatureBlocks:
        return self.fit(X).transform(X)
