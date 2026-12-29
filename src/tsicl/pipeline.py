"""Public forecast inputs and shared preprocessing for the Perceiver."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal

import torch

from .inputs import adapt_inputs, augment_cross_variate_covariates
from .normalization import Standardizer
from .perceiver import Perceiver, PerceiverConfig
from .temporal import TimeGrid

DEFAULT_QUANTILE_LEVELS = tuple(i / 10 for i in range(1, 10))


@dataclass
class _ForecastInputs:
    series: torch.Tensor
    coords: torch.Tensor
    future_coords: torch.Tensor
    covariates: torch.Tensor | None
    labels: torch.Tensor | None
    static_covariates: torch.Tensor | None = None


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
        # The campaign and standalone ABT share the same parameter names.
        if arch in ("perceiver_v6a", "perceiver_factorial"):
            if config.get("experiment") != "ABT":
                raise ValueError("This branch only loads Perceiver ABT. Use exp/dag-v15-ddp for other experiments.")
        elif arch != "perceiver_abt":
            raise ValueError(f"Expected a Perceiver ABT checkpoint, got {arch!r}.")
        # The two experimental heads have identical shapes but different semantics.
        if config.get("monotone_quantiles", True) is not True or not config.get("share_scalar_basis", True):
            raise ValueError("Incompatible experimental checkpoint. Load it with its original model definition.")
        # The overnight prototype stored the mixer separately from the AC backbone.
        if config.get("early_mix", "none") != "none":
            if config.get("experiment") != "N22AC" or config["early_mix"] != "linear":
                raise ValueError("Unsupported experimental mixer. Use the original experiment code.")
            config = {**config, "experiment": "N24Linear"}
        cfg = PerceiverConfig(
            **{f.name: config[f.name] for f in fields(PerceiverConfig) if f.name in config}
        )
        model = Perceiver(cfg)
        weights = checkpoint["ema"]
        if cfg.experiment == "N24Linear" and "horizon_read.norm_q.weight" in weights:
            # Early N24 checkpoints still stored the bypassed AC channel readers.
            weights = {
                name: value for name, value in weights.items()
                if not name.startswith("horizon_read.")
                and not (name.startswith("lat_blocks.") and ".channel_attn." in name)
            }
            weights["role_emb"] = weights["role_emb"][:1]
        model.load_state_dict(weights, strict=True)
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
            "extra": {"arch": "perceiver_abt"},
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
        self._use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.token_budget = token_budget
        if self.token_budget is not None:
            self._positive_int(self.token_budget, "token_budget")
        grid = torch.linspace(
            model.start_quantile, model.end_quantile, model.nb_quantiles, dtype=torch.float64
        )
        self._quantile_grid = grid
        self._quantile_indices = {round(float(q), 8): i for i, q in enumerate(grid.tolist())}
        self._median = int((grid - 0.5).abs().argmin().item())
        self._deciles = sorted(
            {int((grid - q).abs().argmin().item()) for q in DEFAULT_QUANTILE_LEVELS}
        )
        self._all_quantiles = list(range(model.nb_quantiles))
        # Trapezoidal integration weights over the full quantile grid [0, 1] for E[Y].
        if model.nb_quantiles == 1:
            mean_w = torch.ones(1, dtype=torch.float32)
        else:
            edges = torch.cat(
                (
                    torch.zeros(1, dtype=torch.float64),
                    0.5 * (grid[:-1] + grid[1:]),
                    torch.ones(1, dtype=torch.float64),
                )
            )
            mean_w = edges.diff().float()
        self._mean_weights = mean_w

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
        static_covars: torch.Tensor | None = None,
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
            # Build uniform integer steps directly on target device with stride(0) == 0.
            ctx_len = min(context, lookback)
            coords_c = (
                torch.arange(-ctx_len + 1, 1, dtype=torch.float32, device=self.device)
                .view(1, ctx_len, 1)
                .expand(batch, -1, -1)
            )
            future_coords = (
                torch.arange(1, horizon + 1, dtype=torch.float32, device=self.device)
                .view(1, horizon, 1)
                .expand(batch, -1, -1)
            )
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
        if not prevalidated and not torch.isfinite(series[..., 0]).any(dim=1).all():
            raise ValueError("Every forecast lookback must contain an observed target.")
        if covariates is not None:
            covariates = covariates[:, :, first:]
        if series.device != self.device:
            series = series.to(self.device, non_blocking=True)
            if covariates is not None:
                covariates = covariates.to(self.device, non_blocking=True)
            if labels is not None:
                labels = labels.to(self.device, non_blocking=True)
        if static_covars is not None and static_covars.device != self.device:
            static_covars = static_covars.to(self.device, non_blocking=True)
        if coords_c.device != self.device:
            coords_c = coords_c.to(self.device, non_blocking=True)
        if future_coords.device != self.device:
            future_coords = future_coords.to(self.device, non_blocking=True)
        return _ForecastInputs(
            series,
            coords_c,
            future_coords,
            covariates,
            labels,
            static_covars,
        )

    def _autocast(self, device: torch.device) -> torch.amp.autocast:
        enabled = device.type == "cuda" and (
            self._use_bf16 if device == self.device else torch.cuda.is_bf16_supported()
        )
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)

    def _predict(self, data: _ForecastInputs) -> torch.Tensor:
        with self._autocast(data.series.device):
            raw = self.forecaster(
                data.series,
                data.coords,
                data.future_coords,
                series_covar=data.covariates,
                static_covars=data.static_covariates,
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
        static_covars: torch.Tensor | None = None,
        coords_c: torch.Tensor | None = None,
        query_coords: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
        setting: Literal["forecasting"] = "forecasting",
        return_asinh: bool = True,
        extra_futures: torch.Tensor | None = None,
        _prevalidated: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Train on aligned inputs, optionally returning K labels per query.

        Extra paths (B,H,K-1) share the history, covariates and predictions.
        The first returned label is always the original target.
        """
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
        if static_covars is not None and (
            static_covars.ndim not in (2, 3) or static_covars.shape[0] != series_c.shape[0]
        ):
            raise ValueError("static_covars must have shape (B, S) or (B, S, 1).")
        # Normalize alternative labels with the same history-only statistics.
        if extra_futures is not None:
            if extra_futures.ndim != 3 or extra_futures.shape[:2] != target_fut.shape[:2]:
                raise ValueError("extra_futures must have shape (B,H,K-1)")
            target_fut = torch.cat((target_fut, extra_futures), dim=-1)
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
                static_covars=static_covars,
                prevalidated=_prevalidated,
                coords_c=coords_c,
                query_coords=query_coords,
                coords_covar=coords_covar,
            )
        with self._autocast(data.series.device):
            return self.forecaster(
                data.series,
                data.coords,
                data.future_coords,
                series_covar=data.covariates,
                static_covars=data.static_covariates,
                labels=data.labels,
                return_asinh=return_asinh,
            )

    def _rollout(
        self,
        series: torch.Tensor,
        covariates: torch.Tensor | None,
        horizon: int,
        lookback: int,
        denormalize: bool,
        keep_indices: list[int] | None = None,
        prevalidated: bool = False,
        static_covars: torch.Tensor | None = None,
        rollout_paths: int = 5,
    ) -> torch.Tensor:
        """Forecast up to `horizon` steps using deterministic quantile-stratified multi-path rollout."""
        context = series.shape[1]
        batch = series.shape[0]
        known_future = covariates is not None and covariates.shape[2] > context
        out_scaler = None
        if not denormalize:
            out_scaler = Standardizer.fit(series[:, -lookback:])
        forecasts = []
        current_covars = covariates
        n_paths = 1 if horizon <= self.max_target_length else min(rollout_paths, self.forecaster.nb_quantiles)
        path_indices = (
            [self._median]
            if n_paths == 1
            else [
                int((self._quantile_grid - (k + 0.5) / n_paths).abs().argmin().item())
                for k in range(n_paths)
            ]
        )
        target_levels = (
            self._quantile_grid.to(device=series.device, dtype=torch.float32)
            if keep_indices is None
            else self._quantile_grid[keep_indices].to(device=series.device, dtype=torch.float32)
        )
        branched = False
        for start in range(0, horizon, self.max_target_length):
            length = min(self.max_target_length, horizon - start)
            if known_future:
                assert covariates is not None
                base_cov = covariates[:, :, : context + start + length]
                current_covars = base_cov.repeat_interleave(n_paths, dim=0) if branched else base_cov

            data = self._prepare(
                series,
                current_covars,
                length,
                lookback,
                static_covars=static_covars,
                prevalidated=prevalidated,
            )
            quantiles = self._predict(data)
            if not branched:
                forecasts.append(quantiles if keep_indices is None else quantiles[..., keep_indices])
            else:
                pooled = (
                    quantiles.view(batch, n_paths, length, -1)
                    .permute(0, 2, 1, 3)
                    .reshape(batch, length, -1)
                )
                agg = torch.quantile(pooled, target_levels, dim=-1).permute(1, 2, 0)
                forecasts.append(agg)

            if start + length < horizon:
                if not branched and n_paths > 1:
                    # Branch deterministically across stratified quantile trajectories after block 1.
                    branch_vals = (
                        quantiles[..., path_indices]
                        .permute(0, 2, 1)
                        .reshape(batch * n_paths, length, 1)
                    )
                    series = torch.cat((series.repeat_interleave(n_paths, dim=0), branch_vals), dim=1)
                    if current_covars is not None and not known_future:
                        current_covars = current_covars.repeat_interleave(n_paths, dim=0)
                    if static_covars is not None:
                        static_covars = static_covars.repeat_interleave(n_paths, dim=0)
                    branched = True
                else:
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
        point_weights: torch.Tensor,
        static_covars: torch.Tensor | None = None,
        rollout_paths: int = 5,
    ) -> torch.Tensor:
        context = series.shape[1]
        self._check_covariate_length(covars, context, horizon)
        first = max(0, context - lookback)
        series = series[:, first:]
        if not torch.isfinite(series[..., 0]).any(dim=1).all():
            raise ValueError("Every forecast lookback must contain an observed target.")
        if covars is not None:
            covars = covars[:, :, first:]
        channels = 1 + (0 if covars is None else covars.shape[1])
        effective_paths = 1 if horizon <= self.max_target_length else min(rollout_paths, self.forecaster.nb_quantiles)
        cost = channels * (series.shape[1] + min(horizon, self.max_target_length)) * effective_paths
        rows = batch_size if self.token_budget is None else min(batch_size, max(1, self.token_budget // cost))
        keep = sorted(set(point_indices) | set(quantile_indices))
        remap = {idx: pos for pos, idx in enumerate(keep)}
        point_pos = [remap[i] for i in point_indices]
        quant_pos = [remap[i] for i in quantile_indices]
        pw = point_weights.to(self.device)
        outputs = []
        start = 0
        while start < len(series):
            end = min(start + rows, len(series))
            try:
                kept = self._rollout(
                    series[start:end].to(self.device, non_blocking=True),
                    covars[start:end].to(self.device, non_blocking=True)
                    if covars is not None
                    else None,
                    horizon,
                    lookback,
                    denormalize,
                    keep_indices=keep,
                    prevalidated=True,
                    static_covars=static_covars[start:end].to(self.device, non_blocking=True)
                    if static_covars is not None
                    else None,
                    rollout_paths=rollout_paths,
                )
            except torch.cuda.OutOfMemoryError:
                if rows == 1:
                    raise
                rows //= 2
            else:
                point = (kept[..., point_pos] * pw).sum(dim=-1, keepdim=True)
                outputs.append(torch.cat((point, kept[..., quant_pos]), dim=-1).cpu())
                del kept, point
                start = end
                continue
            # The failed call's traceback has been released before retrying.
            torch.cuda.empty_cache()
        return torch.cat(outputs)

    @staticmethod
    def _squeeze_forecast(
        point: torch.Tensor, quantiles: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Squeeze only singleton batch/variate/point dims while always preserving horizon and quantile axes."""
        point = point.squeeze(-1)
        leading = quantiles.ndim - 2  # (B, V) for stacked 4D, or (V,) for ragged 3D
        for dim in range(leading - 1, -1, -1):
            if quantiles.shape[dim] == 1:
                quantiles = quantiles.squeeze(dim)
                point = point.squeeze(dim)
        return point, quantiles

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
        *,
        static_covars=None,
        cross_variate: bool = False,
        rollout_paths: int = 5,
    ):
        """Forecast from TS-ICL tensors, arrays, DataFrames, ragged lists or covariate dicts.

        Point and quantile tensors are (B, V, H, 1) and (B, V, H, Q).
        Ragged inputs return lists in input order.
        """
        self._positive_int(prediction_length, "prediction_length")
        self._positive_int(batch_size, "batch_size")
        self._positive_int(rollout_paths, "rollout_paths")
        if context_length is not None:
            self._positive_int(context_length, "context_length")
        lookback = min(context_length or self.max_context_length, self.max_context_length)
        qs = [round(float(q), 8) for q in quantile_levels]
        if not qs or len(set(qs)) != len(qs) or any(q not in self._quantile_indices for q in qs):
            raise ValueError("Request distinct quantiles from the model's quantile grid.")
        indices = [self._quantile_indices[q] for q in qs]
        if point_estimator not in ("mean", "median"):
            raise ValueError("point_estimator must be mean or median.")
        # The mean estimator integrates the full predictive quantile grid via trapezoidal weights.
        if point_estimator == "median":
            point_indices = [self._median]
            point_weights = torch.ones(1, dtype=torch.float32)
        else:
            point_indices = self._all_quantiles
            point_weights = self._mean_weights
        series, covars, static_c, num_var = adapt_inputs(
            inputs,
            covars,
            prediction_length,
            static_covars=static_covars,
            return_static=True,
        )
        if cross_variate and num_var > 1:
            covars = augment_cross_variate_covariates(series, covars, num_var, prediction_length)
        self.forecaster.eval()

        def run(x, c, s):
            return self._predict_rows(
                x,
                c,
                prediction_length,
                lookback,
                batch_size,
                denormalize,
                indices,
                point_indices,
                point_weights,
                static_covars=s,
                rollout_paths=rollout_paths,
            )

        def split(raw):
            point, quantiles = raw[..., :1], raw[..., 1:]
            return self._squeeze_forecast(point, quantiles) if squeeze_output else (point, quantiles)

        if isinstance(series, torch.Tensor):
            out = run(series, covars, static_c).unflatten(0, (-1, num_var))
            return split(out)

        # Batch matching shapes together, then restore the caller’s sample order.
        buckets = defaultdict(list)
        for i, x in enumerate(series):
            cov = None if covars is None else covars[i]
            stat = None if static_c is None else static_c[i]
            key = (
                x.shape[1],
                x.device,
                None if cov is None else (cov.shape[1:], cov.device),
                None if stat is None else (stat.shape[1:], stat.device),
            )
            buckets[key].append((i, x, cov, stat))
        results = {}
        for group in buckets.values():
            xs = torch.cat([x for _, x, _, _ in group])
            cs = torch.cat([c for _, _, c, _ in group]) if group[0][2] is not None else None
            ss = torch.cat([s for _, _, _, s in group]) if group[0][3] is not None else None
            raw = run(xs, cs, ss)
            for (i, _, _, _), item in zip(group, raw.split([len(x) for _, x, _, _ in group]), strict=True):
                results[i] = split(item)
        return (
            [results[i][0] for i in range(len(series))],
            [results[i][1] for i in range(len(series))],
        )
