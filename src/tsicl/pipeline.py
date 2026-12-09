from collections import defaultdict
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, List, Literal, Sequence, Tuple
from warnings import warn

import numpy as np
import torch
from einops import rearrange
from hydra.utils import instantiate

from .model.network import TSICLNetwork
from .utils import make_grid
from .utils.checkpoint import load_checkpoint
from .utils.data_adapter import adapt_inputs
from .utils.inference import (
    AUTO_TOKEN_BUDGET,
    cpu_token_budget,
    empty_cache,
    is_out_of_memory,
    mps_token_budget,
)
from .utils.scaler import CONSTANT_STD_TOL, CustomStandardScaler, LinearDetrender, znorm_nan
from .utils.tta import apply_domain_postprocess, compute_domain_flags
from .utils.tta import pipeline_options as resolve_tta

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

    checkpoint_version : str, default='tsicl-v2.ckpt'
        Specifies which version of the pre-trained model checkpoint to use when `model_path`
        is `None` or points to a non-existent file (and `allow_auto_download` is true).
        Checkpoints are downloaded from `hf_repo_id`.

    hf_repo_id : str, default='taharnbl/TS-ICL'
        Hugging Face Hub repository ID used to download pretrained checkpoints.

    compile : bool, default=False
        If True, compiles the forecaster's 2D ICL blocks (`VariableAttention` and
        `MultiheadAttentionBlock`), rank-2 value fusion, and latent processor with
        dynamic shapes (`torch.compile(..., dynamic=True)`).

    device : torch.device or str, optional, default=None
        Device used for inference (e.g. `'cuda'`, `'cuda:0'`, `'cpu'`).
        Defaults to `'cuda'` when available, otherwise falls back to `'cpu'`.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        checkpoint_version: str = "tsicl-v2.ckpt",
        allow_auto_download: bool = True,
        hf_repo_id: str = "taharnbl/TS-ICL",
        detrend_threshold: float | None | Literal["auto"] = "auto",
        constant_std_to_one: bool | Literal["auto"] = "auto",
        token_budget: int | Literal["auto"] | None = "auto",
        compile: bool = False,
        device: torch.device | str | None = None,
    ):
        self.model_path = model_path
        self.allow_auto_download = allow_auto_download
        self.checkpoint_version = checkpoint_version
        self.hf_repo_id = hf_repo_id
        self.compile = compile
        self.device = self._resolve_device(device)

        if token_budget not in (None, "auto") and (
            isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0
        ):
            raise ValueError(f"token_budget must be a positive int, 'auto', or None, received {token_budget!r}")
        self.token_budget: int | Literal["auto"] | None = token_budget
        self._budgets: dict[str, int] = {}

        self._load_model()
        self._init_runtime_attrs(
            detrend_threshold=detrend_threshold,
            constant_std_to_one=constant_std_to_one,
        )

    @classmethod
    def from_config(
        cls,
        model_config: dict,
        *,
        forecaster_state_dict: dict | None = None,
        imputer_state_dict: dict | None = None,
        detrend_threshold: float | None | Literal["auto"] = "auto",
        constant_std_to_one: bool | Literal["auto"] = "auto",
        token_budget: int | Literal["auto"] | None = "auto",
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

        if token_budget not in (None, "auto") and (
            isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0
        ):
            raise ValueError(f"token_budget must be a positive int, 'auto', or None, received {token_budget!r}")
        obj.token_budget = token_budget
        obj._budgets = {}

        checkpoint: dict = {"config": model_config}
        if forecaster_state_dict is not None:
            checkpoint["forecaster"] = forecaster_state_dict
        if imputer_state_dict is not None:
            checkpoint["imputer"] = imputer_state_dict
        obj._init_from_checkpoint(checkpoint)
        obj._init_runtime_attrs(
            detrend_threshold=detrend_threshold,
            constant_std_to_one=constant_std_to_one,
        )
        return obj

    def _init_runtime_attrs(
        self,
        *,
        detrend_threshold: float | None | Literal["auto"],
        constant_std_to_one: bool | Literal["auto"],
    ) -> None:
        self.detrend_threshold = (
            getattr(self.forecaster, "detrend_threshold", None)
            if detrend_threshold == "auto"
            else detrend_threshold
        )
        self.constant_std_to_one = bool(
            getattr(self.forecaster, "constant_std_to_one", False)
            if constant_std_to_one == "auto"
            else constant_std_to_one
        )
        # Classification / feature-extraction state (managed by `_feature_mode` and `classify`):
        self._feature_cache = None
        self._query_last_only = False
        self._extracting_features = False

    # ---------------
    # CORE UTILS
    # ---------------

    @contextmanager
    def _feature_mode(
        self,
        query_last_only: bool = True,
        device: torch.device | str | None = None,
    ) -> Generator[None, None, None]:
        """Configure the imputer as a feature extractor (`extract_features`, `classify`), restored on exit.

        - Disables linear detrending so trend classes are preserved.
        - With `query_last_only=True` on univariate series, queries only the last grid point (context
          tokens never attend to queries, halving token count with identical context features).
        - Disables `target_only` on block 12 and the output head so hooks see all `T` context tokens.
        - Temporarily switches `self.device` when `device` is given.
        """
        saved = self.detrend_threshold, self._query_last_only, self._extracting_features, self.device
        self.detrend_threshold = None
        self._query_last_only = bool(query_last_only)
        self._extracting_features = True
        if device is not None:
            self.device = self._resolve_device(device)
        try:
            yield
        finally:
            self.detrend_threshold, self._query_last_only, self._extracting_features, self.device = saved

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
        grid_unit = grid_q / 100.0
        self._median_quantile_index: int = int(np.abs(grid_unit - 0.5).argmin())
        self._decile_indices: List[int] = sorted({int(np.abs(grid_unit - d / 10.0).argmin()) for d in range(1, 10)})

        if self.compile:
            # Compile the forecaster's 2D ICL blocks in-place (preserves state_dict keys) and hot helpers:
            for va in self.forecaster.tf_icl.var_attn:
                va.compile(dynamic=True)
            for block in self.forecaster.tf_icl.tf_icl.blocks:
                block.compile(dynamic=True)
            self.forecaster.tf_icl._rank2_fuse_fn = torch.compile(
                self.forecaster.tf_icl._rank2_fuse_core, dynamic=True
            )
            self.forecaster.encoder._process_latents_fn = torch.compile(
                self.forecaster.encoder._process_latents, dynamic=True
            )

    def _active_budget(self) -> int | None:
        """Return the current per-batch token budget for `self.device`, or `None` when disabled."""
        if self.token_budget is None:
            return None
        kind = self.device.type
        if kind not in self._budgets:
            if self.token_budget != "auto":
                self._budgets[kind] = int(self.token_budget)
            elif kind == "cpu":
                self._budgets[kind] = cpu_token_budget()
            elif kind == "mps":
                self._budgets[kind] = mps_token_budget()
            else:
                self._budgets[kind] = AUTO_TOKEN_BUDGET
        return self._budgets[kind]

    def _units_per_batch(self, tokens_per_unit: int, default: int) -> int:
        """Compute batch size in units from `_active_budget()`, falling back to `default`."""
        budget = self._active_budget()
        if budget is None:
            return max(1, int(default))
        return max(1, budget // max(1, int(tokens_per_unit)))

    def _run_slices_with_oom_retry(
        self,
        n: int,
        per_batch: int,
        tokens_per_unit: int,
        fn: Callable[[int, int], torch.Tensor],
    ) -> List[torch.Tensor]:
        """Run `fn(start, stop)` over `[0, n)`, halving batch size and lowering budget on OOM."""
        kind = self.device.type
        out: List[torch.Tensor] = []
        i = 0
        while i < n:
            k = min(per_batch, n - i)
            try:
                out.append(fn(i, i + k))
                i += k
            except RuntimeError as err:
                if k == 1 or not is_out_of_memory(err):
                    raise
                empty_cache(self.device)
                per_batch = max(1, k // 2)
                if kind in self._budgets:
                    self._budgets[kind] = min(self._budgets[kind], per_batch * max(1, int(tokens_per_unit)))
                warn(
                    f"[Inference] {kind.upper()} OOM with {k} units ({k * tokens_per_unit:,d} tokens): "
                    f"retrying with {per_batch}"
                    + (f", token budget lowered to {self._budgets[kind]:,d}" if kind in self._budgets else "")
                )
        return out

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
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return a callable mapping the model's full quantile grid `(..., Q_all)` to point estimates `(..., 1)`.

        Decoupled from the caller's requested `quantile_levels` (issue #25): `'median'` always reads the
        model's 0.5 quantile and `'mean'` always averages the 9 deciles `[0.1, ..., 0.9]`.
        """
        if point_estimator not in ('mean', 'median'):
            raise ValueError(
                f"Point estimator should be `'mean'` or `'median'`, received `{point_estimator}` instead"
            )
        if point_estimator == 'median':
            med = self._median_quantile_index
            return lambda x: x[..., med : med + 1]
        deciles = self._decile_indices
        return lambda x: x[..., deciles].mean(-1, keepdim=True)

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
            z = self._run_forward(
                series_c=series_c,
                covariates=covars_idx,
                setting=setting,
                prediction_length=prediction_length,
                return_latent_only=True,
            )
            # Encoder returns (B, C, M, D); extract the target channel tokens (index 0):
            if z.ndim == 4:
                z = z[:, 0]
            return z.cpu().detach()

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
        tta: Literal['none', 'lite', 'all'] | None = 'lite',
        clip_nonnegative: bool | None = None,
        integer_round: bool | None = None,
        sign_flip: bool | None = None,
        sort_quantiles: bool | None = None,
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
            Maximum batch size for inference (used when `token_budget=None`).
        quantile_levels : Sequence[float]
            Quantile levels to compute, a subset of `[0.01, 0.02, ..., 0.99]`.
        context_length : int or Sequence[int], optional
            Maximum lookback window length at inference (capped at `max_context_length`).
            Passing a sequence (e.g. `[1024, 4096, 8192]`) enables test-time multi-context
            ensembling by averaging denormalized quantiles across distinct effective lengths.
        denormalize : bool
            Return values in data space (`True`) or z-normalized space (`False`).
        point_estimator : Literal['mean', 'median']
            Pointwise estimator (`'median'` = `q0.5`, `'mean'` = mean of deciles `0.1..0.9`).
        squeeze_output : bool
            If `True`, squeeze unit dimensions in the outputs.
        tta : {'none', 'lite', 'all'}, optional, default='lite'
            Model-free TTA preset (`'lite'`: sort + clip_nonnegative + integer_round;
            `'all'`: `'lite'` + sign_flip). Individual flags override the preset.
        clip_nonnegative, integer_round, sign_flip, sort_quantiles : bool, optional
            Overrides for the corresponding TTA operations.

        Returns
        -------
        point : torch.Tensor or List[torch.Tensor]
            Pointwise forecasts of shape `(B, V, H, 1)` (or list of `(V, H, 1)`).
        quantiles : torch.Tensor or List[torch.Tensor]
            Quantile forecasts of shape `(B, V, H, Q)` (or list of `(V, H, Q)`).
        """
        self._validate_positive_int(prediction_length, 'prediction_length')
        context_lengths = self._resolve_context_lengths(context_length)
        clip_nonneg, round_int, do_sign_flip, do_sort = resolve_tta(
            tta, clip_nonnegative, integer_round, sign_flip, sort_quantiles
        )

        if len(context_lengths) == 1:
            ctx_len = context_lengths[0]
            batch_fn = lambda s, c: self._rollout_f(
                s, c, prediction_length, denormalize, ctx_len,
                clip_nonnegative=clip_nonneg,
                integer_round=round_int,
                sign_flip=do_sign_flip,
                sort_quantiles=do_sort,
            )
        else:
            batch_fn = lambda s, c: self._rollout_f_ensemble(
                s, c, prediction_length, denormalize, context_lengths,
                clip_nonnegative=clip_nonneg,
                integer_round=round_int,
                sign_flip=do_sign_flip,
                sort_quantiles=do_sort,
            )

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
            token_mult=2 if do_sign_flip else 1,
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
        tta: Literal['none', 'lite', 'all'] | None = None,
        clip_nonnegative: bool | None = None,
        integer_round: bool | None = None,
        sign_flip: bool | None = None,
        sort_quantiles: bool | None = None,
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
            Maximum batch size for inference (used when `token_budget=None`).
        quantile_levels : Sequence[float]
            Quantile levels to compute, a subset of `[0.01, 0.02, ..., 0.99]`.
        denormalize : bool
            Return values in data space (`True`) or z-normalized space (`False`).
        point_estimator : Literal['mean', 'median']
            Pointwise estimator (`'median'` = `q0.5`, `'mean'` = mean of deciles `0.1..0.9`).
        replace_by_gt : bool
            If `True`, preserve observed values and only fill `NaN` positions.
        squeeze_output : bool
            If `True`, squeeze unit dimensions in the outputs.
        tta : {'none', 'lite', 'all'}, optional, default=None
            Model-free TTA preset (off by default for imputation).
        clip_nonnegative, integer_round, sign_flip, sort_quantiles : bool, optional
            Overrides for the corresponding TTA operations.

        Returns
        -------
        point : torch.Tensor or List[torch.Tensor]
            Pointwise reconstructions of shape `(B, V, T, 1)` (or list of `(V, T, 1)`).
        quantiles : torch.Tensor or List[torch.Tensor]
            Quantile reconstructions of shape `(B, V, T, Q)` (or list of `(V, T, Q)`).
        """
        clip_nonneg, round_int, do_sign_flip, do_sort = resolve_tta(
            tta, clip_nonnegative, integer_round, sign_flip, sort_quantiles
        )
        return self._predict_main(
            inputs=inputs,
            covars=covars,
            batch_fn=lambda s, c: self._rollout_i(
                s, c, denormalize, replace_by_gt,
                clip_nonnegative=clip_nonneg,
                integer_round=round_int,
                sign_flip=do_sign_flip,
                sort_quantiles=do_sort,
            ),
            batch_size=batch_size,
            quantile_levels=quantile_levels,
            denormalize=denormalize,
            point_estimator=point_estimator,
            squeeze_output=squeeze_output,
            token_mult=2 if do_sign_flip else 1,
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
        tta: Literal['none', 'lite', 'all'] | None = None,
        clip_nonnegative: bool | None = None,
        integer_round: bool | None = None,
        sign_flip: bool | None = None,
        sort_quantiles: bool | None = None,
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """Independently impute the historical series and forecast the future horizon from raw observations."""
        self._validate_positive_int(prediction_length, 'prediction_length')
        # Default to 'lite' for forecast and 'none' for impute unless `tta` is explicitly given:
        imp_opts = resolve_tta(tta, clip_nonnegative, integer_round, sign_flip, sort_quantiles)
        fc_opts = resolve_tta('lite' if tta is None else tta, clip_nonnegative, integer_round, sign_flip, sort_quantiles)

        return self._predict_main(
            inputs=inputs,
            covars=covars,
            batch_fn=lambda s, c: self._rollout_if(
                s, c, prediction_length, denormalize, replace_by_gt,
                impute_tta=imp_opts,
                forecast_tta=fc_opts,
            ),
            prediction_length=prediction_length,
            batch_size=batch_size,
            quantile_levels=quantile_levels,
            denormalize=denormalize,
            point_estimator=point_estimator,
            squeeze_output=squeeze_output,
            token_mult=2 if (imp_opts[2] or fc_opts[2]) else 1,
        )

    def extract_features(
        self,
        inputs,
        multivariate: Literal['cov', 'ind'] = 'cov',
        max_cov: int = 24,
        max_len: int | None = None,
        device: torch.device | str | None = None,
    ):
        """Extract multi-depth pooled feature blocks (`G`, `P`, `A`, `LAST`) from the frozen imputer."""
        from .classification import TSICLFeatureExtractor

        extractor = TSICLFeatureExtractor(
            self,
            device=device,
            mode=multivariate,
            max_cov=max_cov,
            max_len=max_len,
        )
        return extractor.fit_transform(inputs)

    def classify(
        self,
        train_inputs,
        train_labels,
        test_inputs,
        variant: Literal['auto', 'combined', 'last'] | List[str] = 'auto',
        multivariate: Literal['cov', 'ind'] = 'cov',
        max_cov: int = 24,
        max_len: int | None = None,
        return_scores: bool = False,
        return_info: bool = False,
        device: torch.device | str | None = None,
        random_state: int = 0,
        cache_gb: float | None = 4.0,
        stream_above_gb: float | None = 8.0,
    ):
        """Classify time series with the frozen V2 imputer and exact-LOO kernel ridge (no training)."""
        from .classification import classify as _classify

        results = _classify(
            self,
            train_inputs,
            train_labels,
            test_inputs,
            variant=variant,
            multivariate=multivariate,
            max_cov=max_cov,
            max_len=max_len,
            device=device,
            random_state=random_state,
            cache_gb=cache_gb,
            stream_above_gb=stream_above_gb,
        )

        def _pack(labels, scores, info):
            out = (labels,) + ((scores,) if return_scores else ()) + ((info,) if return_info else ())
            return out if len(out) > 1 else labels

        if isinstance(variant, str):
            return _pack(*results[variant])
        return {v: _pack(*r) for v, r in results.items()}

    def clear_feature_cache(self) -> None:
        """Empty the host-memory feature cache populated by `classify`."""
        if self._feature_cache is not None:
            self._feature_cache.clear()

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
        token_mult: int = 1,
    ) -> List[torch.Tensor] | torch.Tensor:
        """Execute `run_batch_fn` across ragged lists (bucketed) or uniform tensors with token-budget OOM retry."""
        if isinstance(inputs, list):
            return self._run_bucketed_list(
                inputs=inputs,
                covars=covars if isinstance(covars, list) else None,
                batch_size=batch_size,
                prediction_length=prediction_length,
                max_lookback=max_lookback,
                run_batch_fn=run_batch_fn,
                preserve_batches=preserve_batches,
                token_mult=token_mult,
            )

        assert covars is None or isinstance(covars, torch.Tensor)
        eff_t = min(inputs.shape[1], max_lookback) if max_lookback is not None else min(inputs.shape[1], self.max_context_length)
        seq_len = eff_t + prediction_length
        n_rows = 1 + (covars.shape[1] if covars is not None else 0)
        tokens_per_row = n_rows * seq_len * token_mult
        per_batch = self._units_per_batch(tokens_per_row, batch_size)

        batch_outs = self._run_slices_with_oom_retry(
            len(inputs),
            per_batch,
            tokens_per_row,
            lambda a, b: run_batch_fn(
                inputs[a:b].to(self.device),
                covars[a:b].to(self.device) if covars is not None else None,
            ),
        )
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
        token_mult: int = 1,
    ) -> List[torch.Tensor]:
        """Group variable-length series by effective shape into token-budgeted GPU mini-batches, preserving order."""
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
                cov_i.shape[1] if cov_i is not None else 0,
                covar_t,
                cov_i.device if cov_i is not None else None,
            )
            buckets[key].append((idx, series_i, cov_i))

        for items in buckets.values():
            all_series = (
                items[0][1] if len(items) == 1 else torch.cat([series for _, series, _ in items], dim=0)
            )
            has_cov = items[0][2] is not None
            all_covars = (
                (items[0][2] if len(items) == 1 else torch.cat([covar for _, _, covar in items], dim=0))
                if has_cov
                else None
            )
            n_rows = 1 + (all_covars.shape[1] if all_covars is not None else 0)
            seq_len = min(all_series.shape[1], self.max_context_length) + prediction_length
            tokens_per_row = n_rows * seq_len * token_mult
            rows_per_batch = self._units_per_batch(tokens_per_row, batch_size)

            parts = self._run_slices_with_oom_retry(
                len(all_series),
                rows_per_batch,
                tokens_per_row,
                lambda a, b, s=all_series, c=all_covars: run_batch_fn(
                    s[a:b].to(self.device),
                    c[a:b].to(self.device) if c is not None else None,
                ),
            )
            out_bucket = torch.cat(parts, dim=0)
            sizes = [series.shape[0] for _, series, _ in items]
            for (item_idx, _, _), pred in zip(items, out_bucket.split(sizes, dim=0)):
                results[item_idx] = pred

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
        token_mult: int = 1,
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """Shared inference driver for `forecast`, `impute`, and `impute_and_forecast`."""
        quantile_indices = self._get_quantile_indices(quantile_levels)
        estimator = self._get_point_estimator(point_estimator)
        self._validate_positive_int(batch_size, 'batch_size')

        inputs, covars, num_var = adapt_inputs(
            inputs=inputs,
            covars=covars,
            prediction_length=prediction_length if prediction_length > 0 else None,
        )

        def _predict_one_batch(series_ctx: torch.Tensor, covar_ctx: torch.Tensor | None) -> torch.Tensor:
            # Slice requested quantiles + decoupled point forecast on device (transfers Q + 1 cols instead of 99):
            yhat = batch_fn(series_ctx, covar_ctx)
            return torch.cat([yhat[..., quantile_indices], estimator(yhat)], dim=-1).cpu().detach()

        packed = self._run_batched(
            inputs=inputs,
            covars=covars,
            num_var=num_var,
            batch_size=batch_size,
            run_batch_fn=_predict_one_batch,
            prediction_length=prediction_length,
            max_lookback=max_lookback,
            preserve_batches=not denormalize or prediction_length > self.max_target_length,
            token_mult=token_mult,
        )

        if isinstance(packed, list):
            point_forecast = [x[..., -1:] for x in packed]
            quantiles: torch.Tensor | List[torch.Tensor] = [x[..., :-1] for x in packed]
            if squeeze_output:
                point_forecast = [x.squeeze() for x in point_forecast]
                quantiles = [x.squeeze() for x in quantiles]
        else:
            point_forecast = packed[..., -1:]
            quantiles = packed[..., :-1]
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
        clip_nonnegative: bool = False,
        integer_round: bool = False,
        sign_flip: bool = False,
        sort_quantiles: bool = False,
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
                clip_nonnegative=clip_nonnegative,
                integer_round=integer_round,
                sign_flip=sign_flip,
                sort_quantiles=sort_quantiles,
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

        # Freeze domain TTA flags on the initial context so rounded/clipped feedback doesn't flip flags mid-rollout:
        tta_flags: dict[str, torch.Tensor] | None = None
        if clip_nonnegative or integer_round:
            lookback_0 = min(ctx_len, self._effective_context_length(context_length))
            tta_flags = compute_domain_flags(series_c[:, -lookback_0:])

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
                clip_nonnegative=clip_nonnegative,
                integer_round=integer_round,
                sign_flip=sign_flip,
                sort_quantiles=sort_quantiles,
                tta_flags=tta_flags,
            )
            yhat.append(yhat_ii)

            if ii < n_rollouts - 1:
                med = self._median_quantile_index
                next_ctx = yhat_ii[..., med : med + 1]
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
        clip_nonnegative: bool = False,
        integer_round: bool = False,
        sign_flip: bool = False,
        sort_quantiles: bool = False,
    ) -> torch.Tensor:
        """Average denormalized forecast quantiles across distinct effective context lengths."""
        ctx_len = series_c.shape[1]
        eff_lengths = sorted({min(ctx_len, c) for c in context_lengths})
        if len(eff_lengths) == 1:
            return self._rollout_f(
                series_c, covariates, prediction_length, denormalize, eff_lengths[0],
                clip_nonnegative=clip_nonnegative,
                integer_round=integer_round,
                sign_flip=sign_flip,
                sort_quantiles=sort_quantiles,
            )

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
            # Defer clip_nonnegative / integer_round until after averaging across context lengths:
            if valid.all():
                yhat_c = self._rollout_f(
                    series_c, covariates, prediction_length, denormalize=True, context_length=c,
                    clip_nonnegative=False, integer_round=False,
                    sign_flip=sign_flip, sort_quantiles=sort_quantiles,
                )
                sum_q = yhat_c if sum_q is None else sum_q + yhat_c
                counts += 1.0
            else:
                cov_valid = covariates[valid] if covariates is not None else None
                yhat_c = self._rollout_f(
                    series_c[valid], cov_valid, prediction_length, denormalize=True, context_length=c,
                    clip_nonnegative=False, integer_round=False,
                    sign_flip=sign_flip, sort_quantiles=sort_quantiles,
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
            min_std = CONSTANT_STD_TOL if self.constant_std_to_one else None
            scaler = CustomStandardScaler(dim=1, epsilon=1e-5, min_std=min_std)
            scaler.fit(series_c[:, -max_c:])
            self.scaler = scaler
            return scaler.transform(avg_q)

        if clip_nonnegative or integer_round:
            flags = compute_domain_flags(series_c[:, -max_c:])
            avg_q = apply_domain_postprocess(avg_q, flags, clip_nonnegative, integer_round)
        return avg_q

    def _rollout_i(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        denormalize: bool,
        replace_by_gt: bool = False,
        clip_nonnegative: bool = False,
        integer_round: bool = False,
        sign_flip: bool = False,
        sort_quantiles: bool = False,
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
                clip_nonnegative=clip_nonnegative,
                integer_round=integer_round,
                sign_flip=sign_flip,
                sort_quantiles=sort_quantiles,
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
                clip_nonnegative=False,
                integer_round=False,
                sign_flip=sign_flip,
                sort_quantiles=sort_quantiles,
            )
            keep_start = 0 if i == 0 else (s + starts[i - 1] + w) // 2
            keep_end = ctx_len if i == len(starts) - 1 else (starts[i + 1] + s + w) // 2
            chunks.append(yhat_w[:, keep_start - s : keep_end - s])

        stacked = torch.cat(chunks, dim=1)
        if replace_by_gt:
            stacked = torch.where(missing.unsqueeze(-1), stacked, series_c.to(stacked.dtype))
        if not denormalize:
            min_std = CONSTANT_STD_TOL if self.constant_std_to_one else None
            scaler = CustomStandardScaler(dim=1, epsilon=1e-5, min_std=min_std)
            scaler.fit(series_c)
            self.scaler = scaler
            return scaler.transform(stacked)

        if clip_nonnegative or integer_round:
            flags = compute_domain_flags(series_c)
            stacked = apply_domain_postprocess(stacked, flags, clip_nonnegative, integer_round)
        return stacked

    def _rollout_if(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        prediction_length: int,
        denormalize: bool,
        replace_by_gt: bool = True,
        impute_tta: Tuple[bool, bool, bool, bool] = (False, False, False, False),
        forecast_tta: Tuple[bool, bool, bool, bool] = (True, True, False, True),
    ) -> torch.Tensor:
        """Run imputation and forecasting independently on raw observations and concatenate `[history, horizon]`."""
        ctx_len = series_c.shape[1]
        if covariates is not None:
            self._validate_forecast_covariate_length(covariates.shape[-2], ctx_len, prediction_length)
            covar_past = covariates[..., :ctx_len, :]
        else:
            covar_past = None

        imp_clip, imp_round, imp_flip, imp_sort = impute_tta
        fc_clip, fc_round, fc_flip, fc_sort = forecast_tta
        yhat_i = self._rollout_i(
            series_c, covar_past, denormalize, replace_by_gt,
            clip_nonnegative=imp_clip, integer_round=imp_round, sign_flip=imp_flip, sort_quantiles=imp_sort,
        )
        yhat_f = self._rollout_f(
            series_c, covariates, prediction_length, denormalize,
            clip_nonnegative=fc_clip, integer_round=fc_round, sign_flip=fc_flip, sort_quantiles=fc_sort,
        )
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
        """Prepare coordinates, detrending, z-normalization, and masks shared by inference and training."""
        bs, ctx_len, _ = series_c.shape

        if setting == 'forecasting':
            lookback_len = min(ctx_len, self._effective_context_length(context_length))
            if coords_c is not None:
                if query_coords is None:
                    raise ValueError("`query_coords` must be provided whenever custom `coords_c` is passed.")
                coords_c = coords_c[:, -lookback_len:]
                query_coords = query_coords[:, ctx_len - lookback_len :]
                coords_t = query_coords[:, lookback_len:]
                grid_len = int(query_coords.shape[1])
            else:
                grid_len = self.max_context_length + self.max_target_length
                grid = make_grid(grid_len, num_samples=bs, device=series_c.device)
                start = self.max_context_length - lookback_len
                coords_c = grid[:, start : self.max_context_length]
                coords_t = grid[:, self.max_context_length : self.max_context_length + prediction_length]
                query_coords = grid[:, start : self.max_context_length + prediction_length]

            if covariates is not None:
                self._validate_forecast_covariate_length(covariates.shape[-2], ctx_len, prediction_length)
                covar_all = covariates[..., ctx_len - lookback_len :, :]
                if coords_covar is not None:
                    coords_covar = coords_covar[:, ctx_len - lookback_len :]
                else:
                    coords_covar = query_coords if covariates.shape[-2] > ctx_len else coords_c
            else:
                covar_all = coords_covar = None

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
                grid_len = int(coords_c.shape[1])
                coords_t = coords_c
                if query_coords is None:
                    query_coords = torch.cat([coords_c, coords_c], dim=1)
                covar_all = torch.cat([covariates, covariates], dim=-2) if covariates is not None else None
                if covariates is not None and coords_covar is None:
                    coords_covar = query_coords
            else:
                grid_len = self.max_context_length
                grid = make_grid(grid_len, num_samples=bs, device=series_c.device)
                coords_c = grid[:, :ctx_len]
                if covariates is None and self._query_last_only:
                    coords_t = coords_c[:, -1:]
                    query_coords = torch.cat([coords_c[:1], coords_t[:1]], dim=1).expand(bs, -1, -1)
                    covar_all = coords_covar = None
                else:
                    coords_t = coords_c
                    query_coords = torch.cat([coords_c[:1], coords_c[:1]], dim=1).expand(bs, -1, -1)
                    covar_all = torch.cat([covariates, covariates], dim=-2) if covariates is not None else None
                    coords_covar = query_coords if covariates is not None else None

        # Lazily move the active submodel to the batch device (keeps unused submodel off GPU):
        model = self.imputer if setting == 'imputation' else self.forecaster
        if next(model.parameters()).device != series_c.device:
            model.to(series_c.device)

        min_std = CONSTANT_STD_TOL if self.constant_std_to_one else None

        # Optional conditional linear detrending (TimesFM-3 style), fitted on observed context:
        detrender: LinearDetrender | None = None
        series_c_in = series_c
        target_fut_in = target_fut
        if self.detrend_threshold is not None:
            detrender = LinearDetrender(threshold=self.detrend_threshold)
            detrender.fit(series_c, coords_c)
            series_c_in = detrender.transform(series_c, coords_c)
            if target_fut is not None:
                target_fut_in = detrender.transform(target_fut, coords_t)

        # Z-normalize context series on observed points only:
        scaler = CustomStandardScaler(dim=1, epsilon=1e-5, min_std=min_std)
        scaler.fit(series_c_in)
        series_c_norm = scaler.transform(series_c_in)
        y_target_norm = scaler.transform(target_fut_in) if target_fut_in is not None else None

        # Expose raw-context z-scaler when detrending is active (`self.scaler`, `denormalize=False`):
        out_scaler = scaler
        if detrender is not None:
            out_scaler = CustomStandardScaler(dim=1, epsilon=1e-5, min_std=min_std)
            out_scaler.fit(series_c)

        missing = torch.isnan(series_c[..., 0])
        context_mask = ~missing if missing.any() else None

        # Z-normalize covariates across their full observed span (`[covar_c, covar_t]` for known, `covar_c` for past-only):
        series_covar = znorm_nan(covar_all, min_std=min_std) if covar_all is not None else None

        return {
            "model": model,
            "series_c": series_c,
            "series_c_norm": series_c_norm,
            "y_target_norm": y_target_norm,
            "coords_c": coords_c,
            "coords_t": coords_t,
            "query_coords": query_coords,
            "series_covar": series_covar,
            "coords_covar": coords_covar,
            "context_mask": context_mask,
            "missing": missing,
            "grid_len": grid_len,
            "scaler": scaler,
            "out_scaler": out_scaler,
            "detrender": detrender,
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
            grid_len=prep["grid_len"],
            target_only=True,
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
        clip_nonnegative: bool = False,
        integer_round: bool = False,
        sign_flip: bool = False,
        sort_quantiles: bool = False,
        tta_flags: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Prepare task coordinates/covariates, detrend & normalize, and run one TS-ICL V2 forward pass."""
        bs, ctx_len, _ = series_c.shape
        prep = self._prepare_forward_inputs(
            series_c=series_c,
            covariates=covariates,
            setting=setting,
            prediction_length=prediction_length,
            context_length=context_length,
        )
        model = prep["model"]
        series_c = prep["series_c"]
        series_c_norm = prep["series_c_norm"]
        coords_c = prep["coords_c"]
        coords_t = prep["coords_t"]
        query_coords = prep["query_coords"]
        series_covar = prep["series_covar"]
        coords_covar = prep["coords_covar"]
        context_mask = prep["context_mask"]
        missing = prep["missing"]
        grid_len = prep["grid_len"]
        scaler = prep["scaler"]
        out_scaler = prep["out_scaler"]
        detrender = prep["detrender"]

        # Sign-flip TTA: run [+x, -x] (and [+cov, -cov]) in one batch while preserving stride(0) == 0 on coords.
        # Since detrending and z-normalization are odd functions, negating normalized tensors is exact.
        model_series = series_c_norm
        model_coords = coords_c
        model_query_coords = query_coords
        model_covar = series_covar
        model_coords_covar = coords_covar
        model_mask = context_mask
        if sign_flip and not return_latent_only:
            model_series = torch.cat([series_c_norm, -series_c_norm], dim=0)
            model_coords = coords_c[:1].expand(2 * bs, -1, -1)
            model_query_coords = query_coords[:1].expand(2 * bs, -1, -1)
            if series_covar is not None:
                model_covar = torch.cat([series_covar, -series_covar], dim=0)
                assert coords_covar is not None
                model_coords_covar = coords_covar[:1].expand(2 * bs, -1, -1)
            if context_mask is not None:
                model_mask = torch.cat([context_mask, context_mask], dim=0)

        out = model(
            series=model_series,
            coords=model_coords,
            target_coords=model_query_coords,
            series_covar=model_covar,
            coords_covar=model_coords_covar,
            mask=model_mask,
            undo_asinh_transform=True,
            return_latent_only=return_latent_only,
            grid_len=grid_len,
            target_only=not self._extracting_features,
        )
        if return_latent_only:
            return out
        if self._extracting_features:
            out = out[:, ctx_len:]

        if save_scaler:
            self.scaler = out_scaler

        if sort_quantiles:
            out = out.sort(dim=-1).values

        if sign_flip:
            pos_out, neg_out = out.chunk(2, dim=0)
            out = (pos_out - neg_out.flip(-1)) * 0.5

        if detrender is not None:
            out = detrender.inv_transform(scaler.inv_transform(out), coords_t)
            if replace_by_gt:
                out = torch.where(missing.unsqueeze(-1), out, series_c.to(out.dtype))
            if not denormalize:
                return out_scaler.transform(out)
        else:
            if replace_by_gt:
                out = torch.where(missing.unsqueeze(-1), out, series_c_norm.to(out.dtype))
            if not denormalize:
                return out
            out = scaler.inv_transform(out)

        if clip_nonnegative or integer_round:
            flags = tta_flags if tta_flags is not None else compute_domain_flags(series_c)
            out = apply_domain_postprocess(out, flags, clip_nonnegative, integer_round)

        return out
