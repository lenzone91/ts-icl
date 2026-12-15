"""Public forecast inputs and shared preprocessing for the Perceiver."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from .inputs import adapt_inputs
from .normalization import LinearDetrender, Standardizer
from .perceiver import Perceiver, PerceiverConfig
from .temporal import TimeGrid

DEFAULT_QUANTILE_LEVELS = tuple(i / 10 for i in range(1, 10))


@dataclass
class _ForecastInputs:
    series: torch.Tensor
    coords: torch.Tensor
    future_coords: torch.Tensor
    covariates: torch.Tensor | None
    mask: torch.Tensor
    scaler: Standardizer
    detrender: LinearDetrender
    labels: torch.Tensor | None


class TSICL:
    """Forecast with a local Incite Perceiver checkpoint."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: torch.device | str | None = None,
        token_budget: int | None = None,
    ) -> None:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        arch = (checkpoint.get("extra") or {}).get("arch")
        config = checkpoint["cfg"]
        legacy_abt = arch == "perceiver_v6a" and config.get("experiment") == "ABT"
        config_cls, model_cls = PerceiverConfig, Perceiver
        if arch == "perceiver_factorial":
            from .ablations import FactorialConfig, FactorialPerceiver

            config_cls, model_cls = FactorialConfig, FactorialPerceiver
        elif arch != "perceiver_abt" and not legacy_abt:
            raise ValueError(f"Expected a Perceiver ABT checkpoint, got {arch!r}.")
        # The two experimental heads have identical shapes but different semantics.
        if config.get("monotone_quantiles", True) is not True or not config.get("share_scalar_basis", True):
            raise ValueError("Incompatible experimental checkpoint. Load it with its original model definition.")
        cfg = config_cls(**{f.name: config[f.name] for f in fields(config_cls) if f.name in config})
        model = model_cls(cfg)
        model.load_state_dict(checkpoint["ema"], strict=True)
        self._init_model(model.eval(), device, token_budget)

    @classmethod
    def from_model(
        cls,
        model: Perceiver,
        *,
        device: torch.device | str | None = None,
        token_budget: int | None = None,
    ) -> TSICL:
        """Attach the forecast pipeline to an existing model."""
        pipeline = cls.__new__(cls)
        pipeline._init_model(model, device, token_budget)
        return pipeline

    def checkpoint_payload(self, state_dict: dict[str, torch.Tensor]) -> dict:
        """Describe weights using the same format as the Incite EMA export."""
        return {
            "cfg": asdict(self.forecaster.cfg),
            "ema": state_dict,
            "extra": {"arch": getattr(self.forecaster, "checkpoint_arch", "perceiver_abt")},
        }

    def _init_model(
        self,
        model: Perceiver,
        device: torch.device | str | None,
        token_budget: int | None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_context_length = model.cfg.max_context_length
        self.max_target_length = model.cfg.max_target_length
        self._positive_int(self.max_context_length, "max_context_length")
        self._positive_int(self.max_target_length, "max_target_length")
        self.forecaster = model.to(self.device)
        self.token_budget = token_budget
        if self.token_budget is not None:
            self._positive_int(self.token_budget, "token_budget")
        grid = np.linspace(model.start_quantile, model.end_quantile, model.nb_quantiles)
        self._quantile_indices = {round(float(q), 8): i for i, q in enumerate(grid)}
        self._median = int(np.abs(grid - 0.5).argmin())
        self._deciles = sorted({int(np.abs(grid - q).argmin()) for q in DEFAULT_QUANTILE_LEVELS})

    @staticmethod
    def _positive_int(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    @staticmethod
    def _check_covariate_length(covariates: torch.Tensor | None, context: int, horizon: int) -> None:
        if covariates is not None and covariates.shape[2] not in (
            context,
            context + horizon,
        ):
            raise ValueError(f"Covariates must contain {context} or {context + horizon} timesteps.")

    def _prepare(
        self,
        series: torch.Tensor,
        covariates: torch.Tensor | None,
        horizon: int,
        lookback: int,
        *,
        labels: torch.Tensor | None = None,
        coords_c: torch.Tensor | None = None,
        query_coords: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
        prevalidated: bool = False,
    ) -> _ForecastInputs:
        """Use the same grid, masks and context statistics for training and inference."""
        batch, context, _ = series.shape
        self._check_covariate_length(covariates, context, horizon)
        first = max(0, context - lookback)
        if coords_c is None:
            if query_coords is not None or coords_covar is not None:
                raise ValueError("Custom query and covariate coordinates require coords_c.")
            # Anchor shorter histories at the same forecast origin as full windows.
            origin = self.max_context_length
            grid = (
                torch.linspace(
                    0.0,
                    1.0,
                    origin + self.max_target_length,
                    dtype=torch.float32,
                    device=series.device,
                )
                .view(1, -1, 1)
                .expand(batch, -1, -1)
            )
            coords_c = grid[:, origin - min(context, lookback) : origin]
            future_coords = grid[:, origin : origin + horizon]
        else:
            if (
                coords_c.shape != series.shape
                or query_coords is None
                or query_coords.shape != (batch, context + horizon, 1)
            ):
                raise ValueError("Expected coords_c (B, T, 1) and query_coords (B, T + H, 1).")
            if not prevalidated:
                TimeGrid.validate(coords_c, query_coords, coords_covar, covariates)
            coords_c = coords_c[:, first:]
            future_coords = query_coords[:, context:]

        series = series[:, first:]
        mask = torch.isfinite(series[..., 0])
        if not prevalidated and not mask.any(dim=1).all():
            raise ValueError("Every forecast lookback must contain an observed target.")
        # Fit on observed history only. Labels use these same statistics.
        detrender = LinearDetrender()
        detrender.fit(series, coords_c, valid=mask.unsqueeze(-1))
        detrended = detrender.transform(series, coords_c)
        scaler = Standardizer.fit(detrended)
        normalized = scaler.normalize(detrended)
        if covariates is not None:
            covariates = covariates[:, :, first:]
            # Future scenarios must never change historical keys, even through scaling.
            history = covariates[:, :, : context - first]
            stats = Standardizer.fit(history, dim=2, eps=1e-7)
            if covariates.size(2) > history.size(2):
                has_past = torch.isfinite(history).any(dim=2, keepdim=True)
                scenario = covariates[:, :, history.size(2) :]
                future = Standardizer.fit(scenario, dim=2, eps=1e-7)
                # Centering a single observation or a constant scenario would erase its level.
                low = scenario.nan_to_num(nan=torch.inf).amin(dim=2, keepdim=True)
                high = scenario.nan_to_num(nan=-torch.inf).amax(dim=2, keepdim=True)
                varies = high > low
                use_future = ~has_past & varies
                stats = Standardizer(
                    torch.where(use_future, future.mean, stats.mean),
                    torch.where(use_future, future.std, stats.std),
                )
            covariates = stats.normalize(covariates)
        if labels is not None:
            labels = scaler.normalize(detrender.transform(labels, future_coords))
        return _ForecastInputs(
            normalized,
            coords_c,
            future_coords,
            covariates,
            mask,
            scaler,
            detrender,
            labels,
        )

    def _predict(self, data: _ForecastInputs) -> torch.Tensor:
        device = data.series.device
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            raw = self.forecaster(
                data.series,
                data.coords,
                data.future_coords,
                series_covar=data.covariates,
                mask=data.mask,
            )
        return raw.float()

    @staticmethod
    def validate_training_grid(series, coords_c, query_coords, coords_covar, covariates, lookback):
        """Check values on the original CPU tensors before asynchronous transfer."""
        TimeGrid.validate(coords_c, query_coords, coords_covar, covariates)
        if not torch.isfinite(series[:, -lookback:, 0]).any(dim=1).all():
            raise ValueError("Every forecast lookback must contain an observed target.")

    def forward_train(
        self,
        series_c: torch.Tensor,
        target_fut: torch.Tensor,
        covariates: torch.Tensor | None = None,
        *,
        coords_c: torch.Tensor | None = None,
        query_coords: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
        setting: Literal["forecasting"] = "forecasting",
        return_asinh: bool = True,
        _prevalidated: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Train on raw aligned tensors (B,T,1), (B,H,1) and optionally (B,C,T[_+H],1)."""
        if setting != "forecasting":
            raise ValueError("This pipeline supports forecast training.")
        if series_c.ndim != 3 or series_c.shape[-1] != 1 or series_c.shape[1] == 0:
            raise ValueError("series_c must have shape (B, T, 1) with a non-empty history.")
        if target_fut.ndim != 3 or target_fut.shape[-1] != 1 or target_fut.shape[0] != series_c.shape[0]:
            raise ValueError("target_fut must have shape (B, H, 1) with the same batch size as series_c.")
        if covariates is not None and (
            covariates.ndim != 4 or covariates.shape[-1] != 1 or covariates.shape[0] != series_c.shape[0]
        ):
            raise ValueError("covariates must have shape (B, C, T or T + H, 1).")
        horizon = target_fut.shape[1]
        if not 0 < horizon <= self.max_target_length:
            raise ValueError(f"Training horizon must be between 1 and {self.max_target_length}.")
        with torch.no_grad():
            data = self._prepare(
                series_c,
                covariates,
                horizon,
                self.max_context_length,
                labels=target_fut,
                prevalidated=_prevalidated,
                coords_c=coords_c,
                query_coords=query_coords,
                coords_covar=coords_covar,
            )
        preds = self._predict(data)
        assert data.labels is not None
        if return_asinh:
            return preds, torch.asinh(data.labels)
        return torch.sinh(preds.clamp(-10.0, 10.0)), data.labels

    def _rollout(
        self,
        series: torch.Tensor,
        covariates: torch.Tensor | None,
        horizon: int,
        lookback: int,
        denormalize: bool,
    ) -> torch.Tensor:
        """Extend history with block medians in original units and refit each window."""
        context = series.shape[1]
        known_future = covariates is not None and covariates.shape[2] > context
        out_scaler = None
        if not denormalize:
            out_scaler = Standardizer.fit(series[:, -lookback:])
        forecasts = []
        current_covars = covariates
        for start in range(0, horizon, self.max_target_length):
            length = min(self.max_target_length, horizon - start)
            if known_future:
                assert covariates is not None
                current_covars = covariates[:, :, : context + start + length]

            data = self._prepare(series, current_covars, length, lookback)
            asinh = self._predict(data)
            quantiles = torch.sinh(asinh.clamp(-10.0, 10.0))
            quantiles = data.detrender.inv_transform(data.scaler.denormalize(quantiles), data.future_coords)
            forecasts.append(quantiles)
            if start + length < horizon:
                series = torch.cat((series, quantiles[..., self._median : self._median + 1]), dim=1)
                if current_covars is not None and not known_future:
                    # Past-only channels become unknown as we advance beyond the observed history.
                    pad = current_covars.new_full((*current_covars.shape[:2], length, 1), torch.nan)
                    current_covars = torch.cat((current_covars, pad), dim=2)
        result = torch.cat(forecasts, dim=1)
        return out_scaler.normalize(result) if out_scaler is not None else result

    def _predict_rows(
        self,
        series: torch.Tensor,
        covars: torch.Tensor | None,
        horizon: int,
        lookback: int,
        batch_size: int,
        denormalize: bool,
        quantile_indices: list[int],
        point_indices: list[int],
    ) -> torch.Tensor:
        context = series.shape[1]
        self._check_covariate_length(covars, context, horizon)
        first = max(0, context - lookback)
        series = series[:, first:]
        if covars is not None:
            covars = covars[:, :, first:]
        channels = 1 + (0 if covars is None else covars.shape[1])
        cost = channels * (series.shape[1] + min(horizon, self.max_target_length))
        rows = batch_size if self.token_budget is None else min(batch_size, max(1, self.token_budget // cost))
        outputs = []
        start = 0
        while start < len(series):
            end = min(start + rows, len(series))
            try:
                full = self._rollout(
                    series[start:end].to(self.device),
                    covars[start:end].to(self.device) if covars is not None else None,
                    horizon,
                    lookback,
                    denormalize,
                )
            except torch.cuda.OutOfMemoryError:
                if rows == 1:
                    raise
                rows //= 2
            else:
                point = full[..., point_indices].mean(dim=-1, keepdim=True)
                outputs.append(torch.cat((point, full[..., quantile_indices]), dim=-1).cpu())
                del full, point
                start = end
                continue
            # The failed call's traceback has been released before retrying.
            torch.cuda.empty_cache()
        return torch.cat(outputs)

    @torch.no_grad()
    def forecast(
        self,
        inputs,
        covars=None,
        prediction_length: int = 0,
        batch_size: int = 64,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
        context_length: int | None = None,
        denormalize: bool = True,
        point_estimator: Literal["mean", "median"] = "mean",
        squeeze_output: bool = True,
    ):
        """Forecast from TS-ICL tensors, arrays, DataFrames, ragged lists or covariate dicts.

        Point and quantile tensors are (B, V, H, 1) and (B, V, H, Q).
        Ragged inputs return lists in input order.
        """
        self._positive_int(prediction_length, "prediction_length")
        self._positive_int(batch_size, "batch_size")
        if context_length is not None:
            self._positive_int(context_length, "context_length")
        lookback = min(context_length or self.max_context_length, self.max_context_length)
        qs = [round(float(q), 8) for q in quantile_levels]
        if not qs or len(set(qs)) != len(qs) or any(q not in self._quantile_indices for q in qs):
            raise ValueError("Request distinct quantiles from the model's quantile grid.")
        indices = [self._quantile_indices[q] for q in qs]
        if point_estimator not in ("mean", "median"):
            raise ValueError("point_estimator must be mean or median.")
        # The mean estimator always averages model deciles, independent of requested quantiles.
        point_indices = [self._median] if point_estimator == "median" else self._deciles
        series, covars, num_var = adapt_inputs(inputs, covars, prediction_length)
        self.forecaster.eval()

        def run(x, c):
            return self._predict_rows(
                x,
                c,
                prediction_length,
                lookback,
                batch_size,
                denormalize,
                indices,
                point_indices,
            )

        def split(raw):
            point, quantiles = raw[..., :1], raw[..., 1:]
            return (point.squeeze(), quantiles.squeeze()) if squeeze_output else (point, quantiles)

        if isinstance(series, torch.Tensor):
            out = run(series, covars).unflatten(0, (-1, num_var))
            return split(out)

        # Batch matching shapes together, then restore the caller’s sample order.
        buckets = defaultdict(list)
        for i, x in enumerate(series):
            cov = None if covars is None else covars[i]
            key = (
                x.shape[1],
                x.device,
                None if cov is None else (cov.shape[1:], cov.device),
            )
            buckets[key].append((i, x, cov))
        results = {}
        for group in buckets.values():
            xs = torch.cat([x for _, x, _ in group])
            cs = torch.cat([c for _, _, c in group]) if group[0][2] is not None else None
            raw = run(xs, cs)
            for (i, _, _), item in zip(group, raw.split([len(x) for _, x, _ in group]), strict=True):
                results[i] = split(item)
        return (
            [results[i][0] for i in range(len(series))],
            [results[i][1] for i in range(len(series))],
        )
