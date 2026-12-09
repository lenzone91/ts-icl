from collections import defaultdict
from pathlib import Path
from typing import Callable, List, Literal, Sequence, Tuple
from warnings import warn

import numpy as np
import torch
from einops import rearrange
from hydra.utils import instantiate

from .model.network import TSICLNetwork
from .utils import batchify, make_grid
from .utils.checkpoint import load_checkpoint
from .utils.data_adapter import adapt_inputs
from .utils.scaler import CustomStandardScaler

DEFAULT_QUANTILE_LEVELS: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class TSICL:
    """Main interface for TS-ICL (Time Series In-Context Learning) foundation model.

    Supports forecasting, imputation, decoupled imputation + forecasting, and latent extraction.

    Parameters
    ----------
    model_path : str or Path, optional, default=None
        Path to the pre-trained model checkpoint file.

        - If provided and the file exists, it's loaded directly.
        - If provided but the file doesn't exist and `allow_auto_download` is true, the version
          specified by `checkpoint_version` is downloaded from Hugging Face Hub (repo: 'taharnbl/TS-ICL')
          to this path.
        - If `None` (default), the version specified by `checkpoint_version` is downloaded from
          Hugging Face Hub (repo: 'taharnbl/TS-ICL') and cached locally in the default
          Hugging Face cache directory (typically `~/.cache/huggingface/hub`).

    allow_auto_download : bool, default=True
        Whether to allow automatic download if the pretrained checkpoint cannot be found at the
        specified `model_path`.

    checkpoint_version : str, default='tsicl-v1.ckpt'
        Specifies which version of the pre-trained model checkpoint to use when `model_path`
        is `None` or points to a non-existent file (and `allow_auto_download` is true).
        Checkpoints are downloaded from `hf_repo_id`.

    hf_repo_id : str, default='taharnbl/TS-ICL'
        Hugging Face Hub repository ID used to download pretrained checkpoints.

    compile : bool, default=False
        If True, compiles the forecaster's ICL Transformer and its other hot paths
        with dynamic shapes for repeated inference.

    device : torch.device or str, optional, default=None
        Device used for inference (e.g. `'cuda'`, `'cuda:0'`, `'cpu'`).
        Defaults to `'cuda'` when available, otherwise falls back to `'cpu'`.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        checkpoint_version: str = 'tsicl-v1.ckpt',
        allow_auto_download: bool = True,
        hf_repo_id: str = 'taharnbl/TS-ICL',
        compile: bool = False,
        device: torch.device | str | None = None,
    ):
        self.model_path = model_path
        self.allow_auto_download = allow_auto_download
        self.checkpoint_version = checkpoint_version
        self.hf_repo_id = hf_repo_id
        self.compile = compile
        self.device = self._resolve_device(device)

        self._load_model()

    @classmethod
    def from_config(
        cls,
        model_config: dict,
        *,
        forecaster_state_dict: dict | None = None,
        imputer_state_dict: dict | None = None,
        compile: bool = False,
        device: torch.device | str | None = None,
    ) -> "TSICL":
        """Build a ``TSICL`` pipeline directly from a Hydra ``model_config`` dict (e.g. from scratch)."""
        obj = cls.__new__(cls)
        obj.model_path = None
        obj.allow_auto_download = False
        obj.checkpoint_version = "from_config"
        obj.hf_repo_id = ""
        obj.compile = compile
        obj.device = obj._resolve_device(device)

        checkpoint: dict = {"config": model_config}
        if forecaster_state_dict is not None:
            checkpoint["forecaster"] = forecaster_state_dict
        if imputer_state_dict is not None:
            checkpoint["imputer"] = imputer_state_dict
        obj._init_from_checkpoint(checkpoint)
        return obj

    # ---------------
    # CORE UTILS
    # ---------------

    def _load_model(self) -> None:
        """Load the checkpoint, instantiate forecaster/imputer, and restore weights."""
        checkpoint = load_checkpoint(
            model_path=self.model_path,
            checkpoint_version=self.checkpoint_version,
            allow_auto_download=self.allow_auto_download,
            hf_repo_id=self.hf_repo_id,
        )
        self._init_from_checkpoint(checkpoint)

    def _init_from_checkpoint(self, checkpoint: dict) -> None:
        """Instantiate forecaster/imputer from an in-memory checkpoint dict."""
        self.model_config = checkpoint["config"]
        self.max_context_length: int = self.model_config["max_context_len"]
        self.max_target_length: int = self.model_config["max_target_len"]

        def _build_submodel(name: str) -> TSICLNetwork:
            net: TSICLNetwork = instantiate(self.model_config)
            if name in checkpoint:
                net.load_state_dict(checkpoint[name])
            else:
                print(f"The checkpoint doesn't contain the {name} state, init as a random model")
            return net.eval()

        self.forecaster: TSICLNetwork = _build_submodel("forecaster")
        self.imputer: TSICLNetwork = _build_submodel("imputer")

        # Precompute quantile level -> output head index lookup (shared by forecaster and imputer):
        tf_icl = self.forecaster.tf_icl
        grid_q = np.linspace(tf_icl.start_quantile * 100, tf_icl.end_quantile * 100, tf_icl.nb_quantiles)
        self._quantile_index_map: dict[float, int] = {round(float(q), 6): i for i, q in enumerate(grid_q)}
        self._median_quantile_index: int | None = self._quantile_index_map.get(50.0)

        if self.compile:
            # Compile the forecaster hot paths only (skip imputer, which is rarely invoked on short slices)
            self.forecaster.tf_icl.tf_icl.compile(dynamic=True)
            self.forecaster.tf_icl._rank2_embed_fn = torch.compile(
                self.forecaster.tf_icl._rank2_embed_core, dynamic=True
            )
            self.forecaster.encoder._process_latents_fn = torch.compile(
                self.forecaster.encoder._process_latents, dynamic=True
            )

    def _effective_context_length(self, context_length: int | None) -> int:
        """Return the effective lookback cap `min(max_context_length, context_length)`."""
        if context_length is None:
            return self.max_context_length
        return min(self.max_context_length, context_length)

    def _resolve_context_lengths(self, context_length: int | Sequence[int] | None) -> list[int]:
        """Normalize `context_length` into a sorted, deduplicated list of capped positive ints."""
        if context_length is None:
            return [self.max_context_length]
        if isinstance(context_length, (str, bytes)):
            raise ValueError(
                f"Arg `context_length` must be a positive int or sequence of positive ints, received {context_length!r}."
            )
        if isinstance(context_length, Sequence):
            if not context_length:
                raise ValueError("`context_length` sequence must not be empty.")
            capped = []
            for c in context_length:
                self._validate_positive_int(c, 'context_length')
                capped.append(min(self.max_context_length, c))
            return sorted(set(capped))
        self._validate_positive_int(context_length, 'context_length')
        return [min(self.max_context_length, context_length)]

    def _get_quantile_indices(self, quantile_levels: Sequence[float]) -> List[int]:
        """Map requested quantile levels in (0, 1) to output-head indices."""
        requested = [round(100 * float(q), 6) for q in quantile_levels]
        if not requested:
            raise ValueError("`quantile_levels` must not be empty.")
        if len(set(requested)) != len(requested):
            raise ValueError(f"`quantile_levels` contains duplicate values: {quantile_levels}")
        try:
            return [self._quantile_index_map[q] for q in requested]
        except KeyError as err:
            raise ValueError(
                f"Misspecified arg `quantile_levels={quantile_levels}`, should be a subset of [0.01, 0.02, ..., 0.99]"
            ) from err

    def _get_point_estimator(
        self,
        point_estimator: Literal['mean', 'median'],
        quantile_indices: List[int],
        quantile_levels: Sequence[float],
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return a callable mapping predicted quantiles `(..., Q)` to point estimates `(..., 1)`."""
        if point_estimator not in ('mean', 'median'):
            raise ValueError(
                f"Point estimator should be `'mean'` or `'median'`, received `{point_estimator}` instead"
            )
        if point_estimator == 'median':
            if self._median_quantile_index in quantile_indices:
                median_idx = quantile_indices.index(self._median_quantile_index)
                return lambda x: x[..., median_idx : median_idx + 1]
            warn(
                f"Point estimator is `median` but `0.5` not in `quantile_levels`={quantile_levels}, "
                "switch to `mean` estimator instead"
            )
        return lambda x: x.mean(-1, keepdim=True)

    @staticmethod
    def _resolve_device(device: torch.device | str | None) -> torch.device:
        """Resolve the inference device, falling back to CPU when CUDA is unavailable."""
        if not torch.cuda.is_available():
            return torch.device('cpu')
        return torch.device('cuda' if device is None else device)

    @staticmethod
    def _validate_positive_int(value: int, name: str) -> None:
        """Ensure `value` is a strictly positive integer (excluding booleans)."""
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Arg `{name}` must be a positive int, received {value!r} instead.")

    @staticmethod
    def _validate_forecast_covariate_length(covar_len: int, context_len: int, horizon_len: int) -> None:
        if covar_len not in (context_len, context_len + horizon_len):
            raise ValueError(
                f"Covariate of seq len {covar_len} does not match "
                f"context len {context_len} or context+horizon len {context_len + horizon_len}"
            )

    # ---------------
    # MAIN UI
    # ---------------

    @torch.no_grad()
    def extract_latent(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | None = None,
        setting: Literal['imputation', 'forecasting'] = 'imputation',
        batch_size: int = 64,
        prediction_length: int = 0,
    ) -> torch.Tensor | List[torch.Tensor]:
        """Extract latent representations from the available context.

        Parameters
        ----------
        inputs
            See `TSICL.impute` or `TSICL.forecast`.
        covars : optional
            See `TSICL.impute` or `TSICL.forecast`.
        setting : Literal['imputation', 'forecasting']
            Whether to use the imputation or forecasting checkpoint.
        batch_size : int
            Maximum batch size for inference.
        prediction_length : int
            Horizon length (required when `setting == 'forecasting'`).

        Returns
        -------
        latents : torch.Tensor or List[torch.Tensor]
            Tensor of shape `(batch, num_variates, num_latents, hidden_dim)` or list of
            `(num_variates, num_latents, hidden_dim)` tensors for ragged inputs.
        """
        if setting not in ('imputation', 'forecasting'):
            raise ValueError(
                f"Arg setting should either be 'imputation' or 'forecasting', received '{setting}' instead"
            )
        if setting == 'forecasting':
            self._validate_positive_int(prediction_length, 'prediction_length')
        self._validate_positive_int(batch_size, 'batch_size')

        is_forecast = setting == 'forecasting'
        inputs, covars, num_var = adapt_inputs(
            inputs=inputs,
            covars=covars,
            prediction_length=prediction_length if prediction_length > 0 else None,
        )

        def _extract_batch(series_c: torch.Tensor, covars_idx: torch.Tensor | None) -> torch.Tensor:
            return self._run_forward(
                series_c=series_c,
                covariates=covars_idx,
                setting=setting,
                prediction_length=prediction_length,
                return_latent_only=True,
            ).cpu().detach()

        return self._run_batched(
            inputs=inputs,
            covars=covars,
            num_var=num_var,
            batch_size=batch_size,
            run_batch_fn=_extract_batch,
            prediction_length=prediction_length if is_forecast else 0,
            max_lookback=self.max_context_length if is_forecast else None,
        )

    @torch.no_grad()
    def forecast(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | np.ndarray | None = None,
        prediction_length: int = 0,
        batch_size: int = 64,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
        context_length: int | Sequence[int] | None = None,
        denormalize: bool = True,
        point_estimator: Literal['mean', 'median'] = 'mean',
        squeeze_output: bool = True,
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """Forecast future values for the given time series.

        Parameters
        ----------
        inputs
            Target time series (may contain `NaN`s): array-like (`(T,)`, `(B, T)`, `(B, T, V)`),
            ragged list of 1D/2D array-likes, or list of dicts with keys `target`,
            `past_covariates`, and optional `future_covariates`.
        covars : optional
            Optional covariates of length `context_length` (past-only) or
            `context_length + prediction_length` (known-future or mixed). Ignored if `inputs`
            is a list of dicts carrying covariate keys.
        prediction_length : int
            Number of timesteps to forecast (horizon).
        batch_size : int
            Maximum batch size for inference.
        quantile_levels : Sequence[float]
            Quantile levels to compute, a subset of `[0.01, 0.02, ..., 0.99]`.
        context_length : int or Sequence[int], optional
            Maximum lookback window length at inference (capped at `max_context_length`).
            Passing a sequence (e.g. `[512, 2048, 4096]`) enables test-time multi-context
            ensembling by averaging denormalized quantiles across distinct effective lengths.
        denormalize : bool
            Return values in data space (`True`) or z-normalized space (`False`).
        point_estimator : Literal['mean', 'median']
            Pointwise aggregation across predicted quantiles.
        squeeze_output : bool
            If `True`, squeeze unit dimensions in the outputs.

        Returns
        -------
        point : torch.Tensor or List[torch.Tensor]
            Pointwise forecasts of shape `(B, V, H, 1)` (or list of `(V, H, 1)`).
        quantiles : torch.Tensor or List[torch.Tensor]
            Quantile forecasts of shape `(B, V, H, Q)` (or list of `(V, H, Q)`).
        """
        self._validate_positive_int(prediction_length, 'prediction_length')
        context_lengths = self._resolve_context_lengths(context_length)

        if len(context_lengths) == 1:
            ctx_len = context_lengths[0]
            batch_fn = lambda s, c: self._rollout_f(s, c, prediction_length, denormalize, ctx_len)
        else:
            batch_fn = lambda s, c: self._rollout_f_ensemble(s, c, prediction_length, denormalize, context_lengths)

        return self._predict_main(
            inputs=inputs,
            covars=covars,
            batch_fn=batch_fn,
            prediction_length=prediction_length,
            batch_size=batch_size,
            quantile_levels=quantile_levels,
            denormalize=denormalize,
            point_estimator=point_estimator,
            squeeze_output=squeeze_output,
            max_lookback=context_lengths[-1],
        )

    @torch.no_grad()
    def impute(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | None = None,
        batch_size: int = 64,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
        denormalize: bool = True,
        point_estimator: Literal['mean', 'median'] = 'mean',
        replace_by_gt: bool = False,
        squeeze_output: bool = True,
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """Impute missing values (`NaN`) in the given time series.

        Parameters
        ----------
        inputs
            Time series with missing values: array-like (`(T,)`, `(B, T)`, `(B, T, V)`),
            ragged list of 1D/2D array-likes, or 2D `pd.DataFrame`.
        covars : optional
            Optional covariates aligned with `inputs` (length `T`), may contain `NaN`s.
        batch_size : int
            Maximum batch size for inference.
        quantile_levels : Sequence[float]
            Quantile levels to compute, a subset of `[0.01, 0.02, ..., 0.99]`.
        denormalize : bool
            Return values in data space (`True`) or z-normalized space (`False`).
        point_estimator : Literal['mean', 'median']
            Pointwise aggregation across predicted quantiles.
        replace_by_gt : bool
            If `True`, preserve observed values and only fill `NaN` positions.
        squeeze_output : bool
            If `True`, squeeze unit dimensions in the outputs.

        Returns
        -------
        point : torch.Tensor or List[torch.Tensor]
            Pointwise reconstructions of shape `(B, V, T, 1)` (or list of `(V, T, 1)`).
        quantiles : torch.Tensor or List[torch.Tensor]
            Quantile reconstructions of shape `(B, V, T, Q)` (or list of `(V, T, Q)`).
        """
        return self._predict_main(
            inputs=inputs,
            covars=covars,
            batch_fn=lambda s, c: self._rollout_i(s, c, denormalize, replace_by_gt),
            batch_size=batch_size,
            quantile_levels=quantile_levels,
            denormalize=denormalize,
            point_estimator=point_estimator,
            squeeze_output=squeeze_output,
        )

    @torch.no_grad()
    def impute_and_forecast(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | np.ndarray | None = None,
        prediction_length: int = 0,
        batch_size: int = 64,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
        denormalize: bool = True,
        point_estimator: Literal['mean', 'median'] = 'mean',
        replace_by_gt: bool = True,
        squeeze_output: bool = True,
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """Independently impute the historical series and forecast the future horizon from raw observations.

        Neither task consumes values generated by the other: the imputer runs on the raw historical
        context (and historical covariate slice), while the forecaster runs independently on the same
        raw context (and full covariates). Outputs are concatenated along time as `[history, horizon]`
        of total length `context_length + prediction_length`.

        Parameters
        ----------
        inputs
            Historical time series (same formats as `TSICL.forecast`).
        covars : optional
            Optional covariates of length `context_length` (past-only) or
            `context_length + prediction_length` (known-future or mixed).
        prediction_length : int
            Number of future timesteps to forecast (horizon).
        batch_size : int
            Maximum batch size for inference.
        quantile_levels : Sequence[float]
            Quantile levels to compute, a subset of `[0.01, 0.02, ..., 0.99]`.
        denormalize : bool
            Return values in data space (`True`) or z-normalized space (`False`).
        point_estimator : Literal['mean', 'median']
            Pointwise aggregation across predicted quantiles.
        replace_by_gt : bool, default=True
            If `True`, keep ground-truth observations on the historical segment and only fill `NaN`s.
        squeeze_output : bool
            If `True`, squeeze unit dimensions in the outputs.

        Returns
        -------
        point : torch.Tensor or List[torch.Tensor]
            Concatenated pointwise `[imputation, forecast]` of shape `(B, V, T + H, 1)`.
        quantiles : torch.Tensor or List[torch.Tensor]
            Concatenated quantile `[imputation, forecast]` of shape `(B, V, T + H, Q)`.
        """
        self._validate_positive_int(prediction_length, 'prediction_length')

        return self._predict_main(
            inputs=inputs,
            covars=covars,
            batch_fn=lambda s, c: self._rollout_if(s, c, prediction_length, denormalize, replace_by_gt),
            prediction_length=prediction_length,
            batch_size=batch_size,
            quantile_levels=quantile_levels,
            denormalize=denormalize,
            point_estimator=point_estimator,
            squeeze_output=squeeze_output,
        )

    # ---------------
    # FORWARD PASS
    # ---------------

    def _run_batched(
        self,
        inputs: List[torch.Tensor] | torch.Tensor,
        covars: List[torch.Tensor] | torch.Tensor | None,
        num_var: int,
        batch_size: int,
        run_batch_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
        prediction_length: int = 0,
        max_lookback: int | None = None,
        preserve_batches: bool = False,
    ) -> List[torch.Tensor] | torch.Tensor:
        """Execute `run_batch_fn` across ragged lists (bucketed) or uniform tensors (`batchify`)."""
        if isinstance(inputs, list):
            return self._run_bucketed_list(
                inputs=inputs,
                covars=covars if isinstance(covars, list) else None,
                batch_size=batch_size,
                prediction_length=prediction_length,
                max_lookback=max_lookback,
                run_batch_fn=run_batch_fn,
                preserve_batches=preserve_batches,
            )

        batch_outs = [
            run_batch_fn(series_ctx, covar_ctx)
            for series_ctx, covar_ctx in zip(
                batchify(inputs, batch_size=batch_size, device=self.device),
                batchify(covars, batch_size=batch_size, device=self.device, batch_len=len(inputs)),
            )
        ]
        return rearrange(torch.cat(batch_outs, 0), '(b c) t d -> b c t d', c=num_var)

    def _run_bucketed_list(
        self,
        inputs: List[torch.Tensor],
        covars: List[torch.Tensor] | None,
        batch_size: int,
        prediction_length: int,
        max_lookback: int | None,
        run_batch_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
        preserve_batches: bool = False,
    ) -> List[torch.Tensor]:
        """Group variable-length series by effective shape into GPU mini-batches, preserving order."""
        if preserve_batches:
            return [
                run_batch_fn(series.to(self.device), covars[idx].to(self.device) if covars is not None else None)
                for idx, series in enumerate(inputs)
            ]

        buckets: dict[tuple, list[tuple[int, torch.Tensor, torch.Tensor | None]]] = defaultdict(list)
        results: dict[int, torch.Tensor] = {}
        for idx, series_i in enumerate(inputs):
            cov_i = covars[idx] if covars is not None else None
            orig_t = series_i.shape[1]
            covar_t = cov_i.shape[2] if cov_i is not None else 0
            if cov_i is not None and prediction_length > 0:
                self._validate_forecast_covariate_length(covar_t, orig_t, prediction_length)

            if max_lookback is not None and orig_t > max_lookback:
                series_i = series_i[:, -max_lookback:, :]
                if cov_i is not None:
                    covar_t = max_lookback + (covar_t - orig_t)
                    cov_i = cov_i[:, :, -covar_t:, :]

            key = (
                series_i.shape[1],
                series_i.device,
                covar_t,
                cov_i.device if cov_i is not None else None,
            )
            buckets[key].append((idx, series_i, cov_i))

        num_var = inputs[0].shape[0]
        items_per_batch = max(1, batch_size // num_var)
        for items in buckets.values():
            for start in range(0, len(items), items_per_batch):
                chunk = items[start : start + items_per_batch]
                if len(chunk) == 1:
                    idx, series, covar = chunk[0]
                    results[idx] = run_batch_fn(
                        series.to(self.device), covar.to(self.device) if covar is not None else None
                    )
                    continue

                batch = torch.cat([series for _, series, _ in chunk]).to(self.device)
                covariates = [covar for _, _, covar in chunk if covar is not None]
                covar_batch = torch.cat(covariates).to(self.device) if covariates else None
                out = run_batch_fn(batch, covar_batch).unflatten(0, (len(chunk), num_var))
                results.update((item[0], pred) for item, pred in zip(chunk, out.unbind(0)))

        return [results[idx] for idx in range(len(inputs))]

    def _predict_main(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | np.ndarray | None,
        batch_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
        prediction_length: int = 0,
        batch_size: int = 64,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
        denormalize: bool = False,
        point_estimator: Literal['mean', 'median'] = 'mean',
        squeeze_output: bool = True,
        max_lookback: int | None = None,
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """Shared inference driver for `forecast`, `impute`, and `impute_and_forecast`."""
        quantile_indices = self._get_quantile_indices(quantile_levels)
        estimator = self._get_point_estimator(point_estimator, quantile_indices, quantile_levels)
        self._validate_positive_int(batch_size, 'batch_size')

        inputs, covars, num_var = adapt_inputs(
            inputs=inputs,
            covars=covars,
            prediction_length=prediction_length if prediction_length > 0 else None,
        )

        def _predict_one_batch(series_ctx: torch.Tensor, covar_ctx: torch.Tensor | None) -> torch.Tensor:
            return batch_fn(series_ctx, covar_ctx)[..., quantile_indices].cpu().detach()

        quantiles = self._run_batched(
            inputs=inputs,
            covars=covars,
            num_var=num_var,
            batch_size=batch_size,
            run_batch_fn=_predict_one_batch,
            prediction_length=prediction_length,
            max_lookback=max_lookback,
            preserve_batches=not denormalize or prediction_length > self.max_target_length,
        )

        if isinstance(quantiles, list):
            point_forecast = [estimator(x) for x in quantiles]
            if squeeze_output:
                point_forecast = [x.squeeze() for x in point_forecast]
                quantiles = [x.squeeze() for x in quantiles]
        else:
            point_forecast = estimator(quantiles)
            if squeeze_output:
                point_forecast = point_forecast.squeeze()
                quantiles = quantiles.squeeze()

        return point_forecast, quantiles

    def _rollout_f(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        prediction_length: int,
        denormalize: bool,
        context_length: int | None = None,
    ) -> torch.Tensor:
        """Run single-step or autoregressive multi-chunk forecasting rollout."""
        if prediction_length <= self.max_target_length:
            return self._run_forward(
                series_c=series_c,
                covariates=covariates,
                setting='forecasting',
                prediction_length=prediction_length,
                context_length=context_length,
                denormalize=denormalize,
                save_scaler=not denormalize,
            )

        n_rollouts = (prediction_length + self.max_target_length - 1) // self.max_target_length
        ctx_len = series_c.shape[1]
        has_future_cov = False
        if covariates is not None:
            self._validate_forecast_covariate_length(covariates.shape[-2], ctx_len, prediction_length)
            has_future_cov = covariates.shape[-2] > ctx_len
            if not has_future_cov:
                # Pad past-only covariates once with NaNs for rolled-out steps so every step is a zero-copy slice.
                pad = torch.full(
                    (*covariates.shape[:-2], (n_rollouts - 1) * self.max_target_length, 1),
                    torch.nan,
                    device=covariates.device,
                    dtype=covariates.dtype,
                )
                covariates = torch.cat([covariates, pad], dim=-2)

        yhat = []
        for ii in range(n_rollouts):
            start = ii * self.max_target_length
            pred_len = min(self.max_target_length, prediction_length - start)
            cov_end = ctx_len + start + (pred_len if has_future_cov else 0)
            covariates_ii = covariates[..., :cov_end, :] if covariates is not None else None

            yhat_ii = self._run_forward(
                series_c=series_c,
                covariates=covariates_ii,
                setting='forecasting',
                prediction_length=pred_len,
                context_length=context_length,
                denormalize=True,
                save_scaler=(ii == 0 and not denormalize),
            )
            yhat.append(yhat_ii)

            if ii < n_rollouts - 1:
                if self._median_quantile_index is not None:
                    next_ctx = yhat_ii[..., self._median_quantile_index : self._median_quantile_index + 1]
                else:
                    next_ctx = yhat_ii.median(dim=-1, keepdim=True).values
                series_c = torch.cat([series_c, next_ctx], dim=1)

        stacked = torch.cat(yhat, dim=1)
        return stacked if denormalize else self.scaler.transform(stacked)

    def _rollout_f_ensemble(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        prediction_length: int,
        denormalize: bool,
        context_lengths: list[int],
    ) -> torch.Tensor:
        """Average denormalized forecast quantiles across distinct effective context lengths."""
        ctx_len = series_c.shape[1]
        eff_lengths = sorted({min(ctx_len, c) for c in context_lengths})
        if len(eff_lengths) == 1:
            return self._rollout_f(series_c, covariates, prediction_length, denormalize, eff_lengths[0])

        max_c = eff_lengths[-1]
        if series_c[:, -max_c:].isnan().all(dim=1).any():
            raise ValueError(
                f"Context window of length {max_c} contains at least one sample with no observed values (all NaNs)."
            )

        sum_q: torch.Tensor | None = None
        counts = torch.zeros(series_c.shape[0], device=series_c.device, dtype=torch.float32)

        for c in eff_lengths:
            valid = ~series_c[:, -c:, 0].isnan().all(dim=1)
            if not valid.any():
                continue
            if valid.all():
                yhat_c = self._rollout_f(series_c, covariates, prediction_length, denormalize=True, context_length=c)
                sum_q = yhat_c if sum_q is None else sum_q + yhat_c
                counts += 1.0
            else:
                cov_valid = covariates[valid] if covariates is not None else None
                yhat_c = self._rollout_f(
                    series_c[valid], cov_valid, prediction_length, denormalize=True, context_length=c
                )
                if sum_q is None:
                    sum_q = torch.zeros(
                        (series_c.shape[0], *yhat_c.shape[1:]), device=yhat_c.device, dtype=yhat_c.dtype
                    )
                sum_q[valid] = sum_q[valid] + yhat_c
                counts[valid] += 1.0

        assert sum_q is not None
        avg_q = sum_q / counts.to(sum_q.dtype).view(-1, 1, 1)
        if not denormalize:
            scaler = CustomStandardScaler(dim=1, epsilon=1e-5)
            scaler.fit(series_c[:, -max_c:])
            self.scaler = scaler
            avg_q = scaler.transform(avg_q)
        return avg_q

    def _rollout_i(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        denormalize: bool,
        replace_by_gt: bool = False,
    ) -> torch.Tensor:
        """Run single-pass imputation or 25%-overlap sliding-window rollout when `T > max_context_length`."""
        ctx_len = series_c.shape[1]
        if ctx_len <= self.max_context_length:
            return self._run_forward(
                series_c=series_c,
                covariates=covariates,
                setting='imputation',
                denormalize=denormalize,
                save_scaler=not denormalize,
                replace_by_gt=replace_by_gt,
            )

        if covariates is not None and covariates.shape[-2] != ctx_len:
            raise ValueError(
                f"Target and covariate have different seq lengths {series_c.shape} vs {covariates.shape}"
            )

        w = self.max_context_length
        overlap = max(1, w // 4)
        stride = max(1, w - overlap)
        starts = list(range(0, ctx_len - w, stride))
        starts.append(ctx_len - w)

        missing = torch.isnan(series_c[..., 0])
        for i, s in enumerate(starts):
            if missing[:, s : s + w].all(dim=1).any():
                raise ValueError(
                    f"Imputation window [{s}:{s + w}] contains at least one sample with no observed values (all NaNs)."
                )
            if i > 0 and missing[:, s : starts[i - 1] + w].all(dim=1).any():
                raise ValueError(
                    f"Large contiguous NaN block spans the entire overlap [{s}:{starts[i - 1] + w}] "
                    "between consecutive imputation windows; not yet supported."
                )

        chunks = []
        for i, s in enumerate(starts):
            cov_w = covariates[..., s : s + w, :] if covariates is not None else None
            yhat_w = self._run_forward(
                series_c=series_c[:, s : s + w],
                covariates=cov_w,
                setting='imputation',
                denormalize=True,
                save_scaler=False,
                replace_by_gt=False,
            )
            keep_start = 0 if i == 0 else (s + starts[i - 1] + w) // 2
            keep_end = ctx_len if i == len(starts) - 1 else (starts[i + 1] + s + w) // 2
            chunks.append(yhat_w[:, keep_start - s : keep_end - s])

        stacked = torch.cat(chunks, dim=1)
        if replace_by_gt:
            stacked = torch.where(missing.unsqueeze(-1), stacked, series_c.to(stacked.dtype))
        if not denormalize:
            scaler = CustomStandardScaler(dim=1, epsilon=1e-5)
            scaler.fit(series_c)
            self.scaler = scaler
            stacked = scaler.transform(stacked)
        return stacked

    def _rollout_if(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        prediction_length: int,
        denormalize: bool,
        replace_by_gt: bool = True,
    ) -> torch.Tensor:
        """Run imputation and forecasting independently on raw observations and concatenate `[history, horizon]`."""
        ctx_len = series_c.shape[1]
        if covariates is not None:
            self._validate_forecast_covariate_length(covariates.shape[-2], ctx_len, prediction_length)
            covar_past = covariates[..., :ctx_len, :]
        else:
            covar_past = None

        yhat_i = self._rollout_i(series_c, covar_past, denormalize, replace_by_gt)
        yhat_f = self._rollout_f(series_c, covariates, prediction_length, denormalize)
        return torch.cat([yhat_i, yhat_f], dim=1)

    def _prepare_forward_inputs(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        setting: Literal['imputation', 'forecasting'],
        prediction_length: int = 0,
        context_length: int | None = None,
        *,
        target_fut: torch.Tensor | None = None,
        coords_c: torch.Tensor | None = None,
        query_coords: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
    ) -> dict:
        """Prepare coordinates, z-normalization, and masks shared by inference and training."""
        bs, ctx_len, _ = series_c.shape

        if setting == 'forecasting':
            lookback_len = min(ctx_len, self._effective_context_length(context_length))
            if coords_c is not None:
                if query_coords is None:
                    raise ValueError("`query_coords` must be provided whenever custom `coords_c` is passed.")
                coords_c = coords_c[:, -lookback_len:]
                query_coords = query_coords[:, ctx_len - lookback_len :]
            else:
                grid = make_grid(self.max_context_length + self.max_target_length, num_samples=bs, device=series_c.device)
                start = self.max_context_length - lookback_len
                coords_c = grid[:, start : self.max_context_length]
                query_coords = grid[:, start : self.max_context_length + prediction_length]

            if covariates is not None:
                self._validate_forecast_covariate_length(covariates.shape[-2], ctx_len, prediction_length)
                covar_c = covariates[..., ctx_len - lookback_len : ctx_len, :]
                covar_all = covariates[..., ctx_len - lookback_len :, :]
                if coords_covar is not None:
                    coords_covar = coords_covar[:, ctx_len - lookback_len :]
                else:
                    coords_covar = query_coords if covariates.shape[-2] > ctx_len else coords_c
            else:
                covar_c = covar_all = coords_covar = None

            series_c = series_c[:, -lookback_len:]
            if series_c.isnan().all(dim=1).any():
                raise ValueError(
                    f"Context window of length {lookback_len} contains at least one sample with no observed values (all NaNs)."
                )
        else:
            if covariates is not None and covariates.shape[-2] != ctx_len:
                raise ValueError(
                    f"Target and covariate have different seq lengths {series_c.shape} vs {covariates.shape}"
                )
            if coords_c is not None:
                if query_coords is None:
                    query_coords = torch.cat([coords_c, coords_c], dim=1)
                covar_c = covariates
                covar_all = torch.cat([covariates, covariates], dim=-2) if covariates is not None else None
                if covariates is not None and coords_covar is None:
                    coords_covar = query_coords
            else:
                grid = make_grid(self.max_context_length, num_samples=bs, device=series_c.device)
                coords_c = grid[:, :ctx_len]
                query_coords = torch.cat([coords_c[:1], coords_c[:1]], dim=1).expand(bs, -1, -1)
                covar_c = covariates
                covar_all = torch.cat([covariates, covariates], dim=-2) if covariates is not None else None
                coords_covar = query_coords if covariates is not None else None

        # Lazily move the active submodel to the batch device (keeps unused submodel off GPU):
        model = self.imputer if setting == 'imputation' else self.forecaster
        if next(model.parameters()).device != series_c.device:
            model.to(series_c.device)

        # Z-normalize context series on observed points only:
        scaler = CustomStandardScaler(dim=1, epsilon=1e-5)
        scaler.fit(series_c)
        series_c_norm = scaler.transform(series_c)
        y_target_norm = scaler.transform(target_fut) if target_fut is not None else None

        missing = torch.isnan(series_c[..., 0])
        context_mask = ~missing if missing.any() else None

        # Z-normalize covariates using historical context `covar_c`:
        series_covar = None
        covariate_observed = None
        covariates_complete = None
        if covar_c is not None:
            assert covar_all is not None
            scaler_cov = CustomStandardScaler(dim=-2, epsilon=1e-7)
            scaler_cov.fit(covar_c)
            series_covar = scaler_cov.transform(covar_all)
            cov_missing = torch.isnan(series_covar[..., 0])
            if cov_missing.any():
                covariate_observed = ~cov_missing
            else:
                covariates_complete = True

        return {
            "model": model,
            "series_c": series_c,
            "series_c_norm": series_c_norm,
            "y_target_norm": y_target_norm,
            "coords_c": coords_c,
            "query_coords": query_coords,
            "series_covar": series_covar,
            "coords_covar": coords_covar,
            "context_mask": context_mask,
            "missing": missing,
            "scaler": scaler,
            "covariate_observed": covariate_observed,
            "covariates_complete": covariates_complete,
        }

    def forward_train(
        self,
        series_c: torch.Tensor,
        target_fut: torch.Tensor,
        covariates: torch.Tensor | None = None,
        *,
        coords_c: torch.Tensor | None = None,
        query_coords: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
        setting: Literal['imputation', 'forecasting'] = 'forecasting',
        return_asinh: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable training forward pass sharing exact inference preprocessing.

        Parameters
        ----------
        series_c : torch.Tensor
            Raw context target values of shape `(B, T_ctx, 1)`. May contain `NaN`s.
        target_fut : torch.Tensor
            Raw ground-truth targets of shape `(B, T_q, 1)` (or `(B, T_ctx, 1)` for imputation).
        covariates : torch.Tensor, optional
            Raw covariates of shape `(B, C, T_cov, 1)` where `T_cov` is `T_ctx` (past-only)
            or `T_ctx + T_q` (known-future / mixed). May contain `NaN`s.
        coords_c, query_coords, coords_covar : torch.Tensor, optional
            Custom continuous timestamps in `[0, 1]` (e.g. irregular grids). When omitted,
            uses the pipeline's standard anchored `make_grid(...)`.
        setting : {'forecasting', 'imputation'}, default='forecasting'
            Selects `self.forecaster` or `self.imputer` and corresponding coordinate setup.
        return_asinh : bool, default=True
            When `True`, returns `(preds_asinh, asinh(y_target_norm))` for numerically stable
            training in compressed `asinh` space. When `False`, returns `(sinh(preds), y_target_norm)`.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            `(preds, y_target)` of shapes `(B, T_q, nb_quantiles)` and `(B, T_q, 1)`.
        """
        prediction_length = target_fut.shape[1] if setting == 'forecasting' else 0
        with torch.no_grad():
            prep = self._prepare_forward_inputs(
                series_c=series_c,
                covariates=covariates,
                setting=setting,
                prediction_length=prediction_length,
                target_fut=target_fut,
                coords_c=coords_c,
                query_coords=query_coords,
                coords_covar=coords_covar,
            )

        preds = prep["model"](
            series=prep["series_c_norm"],
            coords=prep["coords_c"],
            target_coords=prep["query_coords"],
            series_covar=prep["series_covar"],
            coords_covar=prep["coords_covar"],
            mask=prep["context_mask"],
            undo_asinh_transform=not return_asinh,
            covariate_observed=prep["covariate_observed"],
            covariates_complete=prep["covariates_complete"],
        )
        y_target = prep["y_target_norm"]
        assert y_target is not None
        if return_asinh:
            y_target = torch.asinh(y_target)
        return preds, y_target

    def _run_forward(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        setting: Literal['imputation', 'forecasting'],
        prediction_length: int = 0,
        context_length: int | None = None,
        denormalize: bool = False,
        save_scaler: bool = False,
        return_latent_only: bool = False,
        replace_by_gt: bool = False,
    ) -> torch.Tensor:
        """Prepare task coordinates/covariates and run one TS-ICL forward pass."""
        prep = self._prepare_forward_inputs(
            series_c=series_c,
            covariates=covariates,
            setting=setting,
            prediction_length=prediction_length,
            context_length=context_length,
        )
        out = prep["model"](
            series=prep["series_c_norm"],
            coords=prep["coords_c"],
            target_coords=prep["query_coords"],
            series_covar=prep["series_covar"],
            coords_covar=prep["coords_covar"],
            mask=prep["context_mask"],
            undo_asinh_transform=True,
            return_latent_only=return_latent_only,
            covariate_observed=prep["covariate_observed"],
            covariates_complete=prep["covariates_complete"],
        )
        if return_latent_only:
            return out

        scaler = prep["scaler"]
        if save_scaler:
            self.scaler = scaler
        if replace_by_gt:
            out = torch.where(prep["missing"].unsqueeze(-1), out, prep["series_c_norm"].to(out.dtype))
        if denormalize:
            out = scaler.inv_transform(out)

        return out
