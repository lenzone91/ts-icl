from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Literal, Sequence, Tuple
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
from .utils.task_utils import prepare_context_tensors


class TSICL:
    """Main interface for TS-ICL (Time Series In-Context Learning) foundation model.

    Support both imputation and forecasting tasks.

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

        self.model_path          = model_path
        self.allow_auto_download = allow_auto_download
        self.checkpoint_version  = checkpoint_version
        self.hf_repo_id          = hf_repo_id
        self.compile             = compile
        self.device              = self._resolve_device(device)
        
        # load model:
        self._load_model()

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

        self.model_config = checkpoint["config"]
        self.forecaster: TSICLNetwork = instantiate(self.model_config)
        self.imputer: TSICLNetwork = instantiate(self.model_config)

        # context / target lengths:
        self.max_context_length: int = self.model_config["max_context_len"]
        self.max_target_length: int = self.model_config["max_target_len"]

        # grid lengths:
        self._grid_len_imputation = self.max_context_length
        self._grid_len_forecasting = self.max_context_length + self.max_target_length

        # load weights:
        if "forecaster" in checkpoint:
            self.forecaster.load_state_dict(checkpoint["forecaster"])
        else:
            print("The checkpoint doesn't contain the forecaster state, init as a random model")
        if "imputer" in checkpoint:
            self.imputer.load_state_dict(checkpoint["imputer"])
        else:
            print("The checkpoint doesn't contain the imputer state, init as a random model")

        self.forecaster.eval()
        self.imputer.eval()
        self._model_devices: dict[str, torch.device | None] = {'forecasting': None, 'imputation': None}

        # precompute quantile level -> output head index lookup (same for forecaster and imputer):
        tf_icl = self.forecaster.tf_icl
        grid_q = np.linspace(tf_icl.start_quantile * 100, tf_icl.end_quantile * 100, tf_icl.nb_quantiles)
        self._quantile_index_map: dict[float, int] = {round(float(q), 6): i for i, q in enumerate(grid_q)}

        if self.compile:
            # Compile the forecaster hot paths only (skip imputer, which is rarely invoked on short slices)
            self.forecaster.tf_icl.tf_icl.compile(dynamic=True)
            self.forecaster.tf_icl._rank2_embed_fn = torch.compile(
                self.forecaster.tf_icl._rank2_embed_core, dynamic=True
            )
            self.forecaster.encoder._process_latents_fn = torch.compile(
                self.forecaster.encoder._process_latents, dynamic=True
            )

    def _get_quantile_indices(
        self,
        quantile_levels: Sequence[float]
    ) -> List[int]:
        """Get the indices of selected quantiles in TS-ICL's output head.

        Parameters
        ----------
        quantile_levels : Sequence[float]
            Selected quantile levels in (0, 1).

        Returns
        -------
        quantile_indices : List[int]
            List of quantile indices for slicing the output head.

        Raises
        ------
        ValueError
            If `quantile_levels` is empty, contains duplicates, or has a level not in the output distribution.
        """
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
        """Return a callable mapping predicted quantiles `(..., Q)` to point estimates `(..., 1)`.

        Parameters
        ----------
        point_estimator : Literal['mean', 'median']
            Aggregation strategy across the selected quantiles.
        quantile_indices : List[int]
            Output-head indices corresponding to `quantile_levels`.
        quantile_levels : Sequence[float]
            Requested quantile levels (used for the fallback warning when `0.5` is missing).

        Returns
        -------
        estimator : Callable[[torch.Tensor], torch.Tensor]
            Function extracting the median slice (if requested and present) or the mean over quantiles.

        Raises
        ------
        ValueError
            If `point_estimator` is not `'mean'` or `'median'`.
        """
        if point_estimator not in ('mean', 'median'):
            raise ValueError(
                f"Point estimator should be `'mean'` or `'median'`, received `{point_estimator}` instead"
            )
        if point_estimator == 'median':
            median_head_idx = self._quantile_index_map.get(50.0)
            if median_head_idx in quantile_indices:
                median_idx = quantile_indices.index(median_head_idx)
                return lambda x: x[..., median_idx:(median_idx + 1)]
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
    def _validate_batch_size(batch_size: int) -> None:
        """Ensure `batch_size` is a strictly positive integer (excluding booleans)."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"Arg `batch_size` must be a positive int, received {batch_size!r} instead.")

    # ---------------
    # TASK UTILS
    # ---------------

    def _impute_covariates(self, covariates: torch.Tensor) -> torch.Tensor:
        """Impute missing values channel-by-channel in a covariate tensor `(bs, C, T, 1)`.

        Processes each covariate channel separately so batch-level `min_missing` statistics
        in `prepare_context_tensors` remain independent across channels.
        """
        imputed_channels = []
        for c in range(covariates.shape[-3]):
            imputed_c, _ = self.impute(
                inputs          = covariates[..., c, :, :],
                batch_size      = len(covariates),
                denormalize     = True,
                point_estimator = 'median',
                replace_by_gt   = True,
                squeeze_output  = False,
            )  # (b, 1, t, 1)
            assert isinstance(imputed_c, torch.Tensor)
            imputed_channels.append(imputed_c)
        return torch.cat(imputed_channels, dim=1).to(covariates.device)

    def _get_context_target_coords_f(
        self,
        grid: torch.Tensor,
        series_c: torch.Tensor,
        horizon_len: int,
        covariates: torch.Tensor | None = None,
        allow_auto_complete: bool = False,
        allow_covar_forecast: bool = False,
        context_length: int | None = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Extract context and target tensors of the forecasting task.

        Parameters
        ----------
        grid : torch.Tensor
            Raw time grid of shape `(bs, T_grid, 1)`.

        series_c : torch.Tensor
            Tensor of past values of shape `(bs, T, 1)`.

        horizon_len : int
            Prediction length.

        covariates : torch.Tensor, optional
            Tensor of covariates of shape `(bs, C, T_cov, 1)`
            where T_cov=T (past-only) or T_cov=T+H (fully observed).

        allow_auto_complete : bool
            If True, will impute missing values in lookback and covariates before forecasting.

        allow_covar_forecast : bool
            If True, will forecast past-only covariates and use it as extended context.
        
        Returns
        -------
        out : Dict[str, torch.Tensor]
            Dict with keys `coords_c` (context coordinates), `coords_t` (target coordinates),
            `series_c` (context values), `series_t` (target values),
            `covar_c` (context covariates, if any), `covar_t` (target covariates, if any).
        """
        
        if allow_auto_complete:

            if series_c.isnan().any():
                imputed_lookback, _ = self.impute(
                    inputs              = series_c,
                    batch_size          = len(series_c),
                    denormalize         = True,
                    point_estimator     = 'median',
                    replace_by_gt       = True,
                    squeeze_output      = False
                ) # (b t 1)
                assert isinstance(imputed_lookback, torch.Tensor)
                series_c = imputed_lookback.to(series_c.device).squeeze(1)
                # imputed_lookback has shape (b c t 1) with c=1
                # (c is already in batch dim at this stage)
            if isinstance(covariates, torch.Tensor) and covariates.isnan().any():
                covariates = self._impute_covariates(covariates)
        
        has_covar       = isinstance(covariates, torch.Tensor)
        covar_on_future = False

        effective_context_len = (
            self.max_context_length
            if context_length is None
            else min(self.max_context_length, context_length)
        )
        lookback_len = min(series_c.shape[1], effective_context_len)

        grid_threshold = self.max_context_length
        coords_c = grid[:,(grid_threshold-lookback_len):grid_threshold]
        coords_t = grid[:,grid_threshold:(grid_threshold+horizon_len)]

        # handle covar:
        if has_covar:

            # safety check (both past-only and fully-observed lengths):
            self._validate_forecast_covariate_length(covariates.shape[-2], series_c.shape[-2], horizon_len)

            # determine whether the covariates are past-only or fully-observed:
            covar_on_future = covariates.shape[-2] > series_c.shape[-2]

            # get covariates on the horizon only:
            covar_t = covariates[..., -horizon_len:, :] if covar_on_future else None

            # get covariates on the lookback (max_context_len) only:
            covariates_c = covariates[..., :-horizon_len, :] if covar_on_future else covariates
            covariates_c = covariates_c[..., -lookback_len:,:] #
            assert covariates_c is not None

            # covariates_c: (b, c, t, 1)

            # optionally, forecast past-only covariates and use as GT:
            if (not covar_on_future) and (allow_covar_forecast):
                covar_t, _ = self.forecast(
                    inputs            = rearrange(covariates_c, 'b c t 1 -> b t c'),
                    prediction_length = horizon_len,
                    batch_size        = len(covariates_c),
                    context_length    = effective_context_len,
                    denormalize       = True,
                    point_estimator   = 'median',
                    squeeze_output    = False
                )
                covar_on_future = True
                assert isinstance(covar_t, torch.Tensor)
                covar_t = covar_t.to(series_c.device)
        else:
            covariates_c, covar_t = None, None

        # make sure we don't exceed max context len:
        series_c = series_c[:,-lookback_len:]
        if series_c.isnan().all(dim=1).any():
            raise ValueError(
                f"Context window of length {lookback_len} contains at least one sample with no observed values (all NaNs)."
            )

        out = prepare_context_tensors(
            grid        = coords_c,
            series_c    = series_c,
            covariates  = covariates_c
            
        )
        out['coords_t'] = coords_t

        if covar_on_future:
            assert isinstance(covar_t, torch.Tensor)
            out['covar_t'] = covar_t # (bs, C, query_seq_len, 1)

        return out

    @staticmethod
    def _validate_forecast_covariate_length(covar_len: int, context_len: int, horizon_len: int) -> None:
        if covar_len not in (context_len, context_len + horizon_len):
            raise ValueError(
                f"Covariate of seq len {covar_len} does not match "
                f"context len {context_len} or context+horizon len {context_len + horizon_len}"
            )
    
    def _get_context_target_coords_i(
        self,
        grid: torch.Tensor,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None = None,
        allow_auto_complete: bool = False,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Extract context and target tensors of the imputation task.

        Parameters
        ----------
        grid : torch.Tensor
            Raw time grid of shape `(bs, T_grid, 1)`.

        series_c : torch.Tensor
            Tensor of context values of shape `(bs, T, 1)`.

        covariates : torch.Tensor, optional
            Tensor of covariates of shape `(bs, c, T, 1)`.

        allow_auto_complete : bool, default=`False`
            Allow imputation of the missing covariates, if any, and use the reconstructed covariates
            to impute the target time series.
        
        Returns
        -------
        out : Dict[str, torch.Tensor]
            Dict with keys `coords_c` (context coordinates), `coords_t` (target coordinates),
            `series_c` (context values), `series_t` (target values),
            `covar_c` (context covariates, if any), `covar_t` (target covariates, if any).
        """

        # grid (bs, T, 1)
        seq_len   = series_c.shape[1]
        grid      = grid[:,:seq_len,:]

        if isinstance(covariates, torch.Tensor) and covariates.shape[-2] != seq_len:
            raise ValueError(
                f"Target and covariate have different seq lengths {series_c.shape} vs {covariates.shape}"
            )

        # optionally, use TS-ICL to fill missing values in the covariates:
        if allow_auto_complete and isinstance(covariates, torch.Tensor) and covariates.isnan().any():
            covariates = self._impute_covariates(covariates)
        
        out = prepare_context_tensors(
            grid       = grid,
            series_c   = series_c,
            covariates = covariates
        )

        # set targets:
        # (NB: we query the entire grid, context + missing points)
        out['coords_t'] = grid # (bs, seq_len, 1)
        if isinstance(covariates, torch.Tensor):
            out['covar_t'] = covariates   # (bs, C, query_seq_len, 1)

        return out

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
        prediction_length: int = 0
    ) -> torch.Tensor | List[torch.Tensor]:
        """
        Extract latent representation from the available context.

        Parameters
        ----------
        inputs
            See `TSICL.impute` or `TSICL.forecast`.
        
        covars : optional
            See `TSICL.impute` or `TSICL.forecast`.
        
        setting : Literal['imputation', 'forecasting']
            Whether the representation is computed from the imputation or the forecasting checkpoint.

        batch_size : int
            The batch size used for prediction.
            
        Returns
        -------
        all_latents : torch.Tensor or List[torch.Tensor]
            Extracted representations as a Tensor or a list of Tensors.
            If Tensor, the output shape is `(batch, num_variates, num_latents, hidden_dim)`, otherwise
            each element of the list has shape `(num_variates, num_latents, hidden_dim)`.
        """

        if setting not in ['imputation', 'forecasting']:
            raise ValueError(
                f"Arg setting should either be 'imputation' or 'forecasting', received '{setting}' instead"
            )

        self._validate_batch_size(batch_size)

        inputs, covars, num_var = adapt_inputs(
            inputs            = inputs,
            covars            = covars,
            prediction_length = prediction_length if prediction_length > 0 else None,
        )

        def _extract_batch(series_c: torch.Tensor, covars_idx: torch.Tensor | None) -> torch.Tensor:
            z_ = self._run_forward(
                series_c           = series_c,
                covariates         = covars_idx,
                prediction_length  = prediction_length,
                setting            = setting,
                denormalize        = False,
                save_scaler        = False,
                return_latent_only = True,
            )  # (bs, num_tokens, hidden_dim)
            return z_.cpu().detach()

        return self._run_batched(
            inputs            = inputs,
            covars            = covars,
            num_var           = num_var,
            batch_size        = batch_size,
            run_batch_fn      = _extract_batch,
            prediction_length = prediction_length if setting == 'forecasting' else 0,
        )

    @torch.no_grad()
    def forecast(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | np.ndarray | None = None,
        prediction_length: int = 0,
        batch_size: int = 64,
        quantile_levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        context_length: int | None = None,
        denormalize: bool = True,
        point_estimator: Literal['mean', 'median'] = 'mean',
        allow_auto_complete: bool = False,
        allow_covar_forecast: bool = False,
        squeeze_output: bool = True
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """
        Forecast future values for the given time series.

        Parameters
        ----------
        inputs
            The time series to forecast.
            May contain `NaN`s.
            Can be one of:

            * A multi-dimensional array-like (`torch.Tensor` or `np.ndarray`).
            If 1D, the array has shape `(context_length,)`.
            If 2D, the array has shape `(batch, context_length)`.
            If 3D, the array has shape `(batch, context_length, num_variates)` with `num_variates >= 1`.

            * A list of array-likes (`torch.Tensor` or `np.ndarray`), where each element is either 1D or 2D.
            If 1D, the array has shape `(context_length,)`.
            If 2D, the array has shape `(context_length, num_variates)`.
            *The `context_length`s may be different across elements of the list, not the `num_variates`*.
            
            * A list of dictionaries, where each dictionary may have the following keys.
                1. `target` (required): multi-dimensional array-likes (`torch.Tensor` or `np.ndarray`).
                If 1D, the array has shape `(context_length,)`.
                If 2D, the array has shape `(context_length, num_variates)`.
                Forecasts will be generated for items in `target`.
                2. `past_covariates` (optional): a dict of past-only covariates or past values of known future covariates.
                The keys of the dict
                must be names of the covariates and values must be 1-d `torch.Tensor` or `np.ndarray`
                with length equal to the `context_length` of `target`.
                3. `future_covariates` (optional): a dict of future values of known future covariates.
                The keys of the dict must be names of the
                covariates and values must be 1-d `torch.Tensor` or `np.ndarray` with length equal to the `prediction_length`.
                All keys in `future_covariates` must be a subset of the keys in `past_covariates`.

        covars (optional)
            The optional covariates available to help forecasting `inputs`.
            Each covariate has length `covar_length` where either
            `covar_length = context_length` (past-only) or
            `covar_length = context_length + prediction_length` (fuly-observed).
            Each covariate may contain `NaN` values observed at arbitrary timesteps.

            If `inputs` is a list of dicts, with keys `past_covariates` or `future_covariates`,
             `covars` will be overwritten by `inputs`.

            * A multi-dimensional array-like (`torch.Tensor` or `np.ndarray`).
            If 1D, the array has shape `(covar_length,)`.
            If 2D, the array has shape `(batch, covar_length)`.
            If 3D, the array has shape `(batch, covar_length, num_variates)` with `num_variates >= 1`.

            * A list of array-likes (`torch.Tensor` or `np.ndarray`), where each element is either 1D or 2D.
            If 1D, the array has shape `(covar_length,)`.
            If 2D, the array has shape `(covar_length, num_variates)`.
            *The `covar_length`s may be different across elements of the list, not the `num_variates`*.

        prediction_length : int
            Number of timesteps to forecast (horizon).
        
        batch_size : int
            The batch size used for prediction.

        quantile_levels : List[float]
            Quantile levels to compute, by default [0.1, 0.2, ..., 0.9].
            Must be a subset of [0.01, 0.02, ..., 0.99].
        
        context_length : int, optional
            Maximum length used for the lookback window at inference.
            Defaults to the model maximum length, 4096.
        
        denormalize : bool
            Whether to return z-normalized values (`False`) or denormalized values in data space (`True`).
        
        point_estimator : Literal['mean', 'median']:
            Set pointwise estimator as the `mean` of all quantiles or as the 0.5 quantile (`'median'`).
        
        allow_auto_complete : bool
            Allow imputation of both the lookback window and/or the missing covariates, if any,
            and use the reconstructed values as extended context for the target time series.

        allow_covar_forecast : bool
            Allow forecasting of past-only covariates and use forecasted values as
            extended context for the target time series.
        
        squeeze_output : bool
            If `True` squeeze all unit dims in the outputs.

        Returns
        -------
        mean : torch.Tensor or List[torch.Tensor]
            A batched torch Tensor or a list of torch Tensors containing containing the pointwise forecasts.
            If Tensor, the output shape is `(batch, num_variates, prediction_length, 1)`, otherwise
            each element of the list has shape `(num_variates, prediction_length, 1)`.

        quantiles : torch.Tensor or List[torch.Tensor]
            A batched torch Tensor or a list of torch Tensors containing quantile forecasts.
            If Tensor, the output shape is `(batch, num_variates, prediction_length, len(quantile_levels))`, otherwise
            each element of the list has shape `(num_variates, prediction_length, len(quantile_levels))`.
        """

        if isinstance(prediction_length, bool) or not isinstance(prediction_length, int) or prediction_length <= 0:
            raise ValueError(
                f"arg `prediction_length` should be a positive int, received {prediction_length!r} instead"
            )
        if context_length is not None and (isinstance(context_length, bool) or not isinstance(context_length, int) or context_length <= 0):
            raise ValueError(
                f"arg `context_length` should be a positive int or None, received {context_length!r} instead"
            )
        
        return self._predict_main(
            pred_fn              = self._rollout_f,
            inputs               = inputs,
            covars               = covars,
            prediction_length    = prediction_length,
            batch_size           = batch_size,
            quantile_levels      = quantile_levels,
            denormalize          = denormalize,
            point_estimator      = point_estimator,
            squeeze_output       = squeeze_output,
            allow_auto_complete  = allow_auto_complete,
            allow_covar_forecast = allow_covar_forecast,
            context_length       = context_length,
        )
    
    @torch.no_grad()
    def impute(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | None = None,
        batch_size: int = 64,
        quantile_levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        denormalize: bool = True,
        point_estimator: Literal['mean', 'median'] = 'mean',
        allow_auto_complete: bool = False,
        replace_by_gt: bool = False,
        squeeze_output: bool = True
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """
        Impute missing values in the given time series.

        Parameters
        ----------
        inputs
            The time series with missing values (`NaN`) to fill in.
            Can be one of:

            * A multi-dimensional array-like (`torch.Tensor` or `np.ndarray`).
            If 1D, the array has shape `(context_length,)`.
            If 2D, the array has shape `(batch, context_length)`.
            If 3D, the array has shape `(batch, context_length, num_variates)` with `num_variates >= 1`.

            * A list of array-likes (`torch.Tensor` or `np.ndarray`), where each element is either 1D or 2D.
            If 1D, the array has shape `(context_length,)`.
            If 2D, the array has shape `(context_length, num_variates)`.
            *The `context_length`s may be different across elements of the list, not the `num_variates`*.
            
            * A 2-dimensional `pd.DataFrame` of shape `(batch, context_length)`.

        covars : optional
            The optional covariates available to help imputing `inputs`.
            The covariates must be aligned on the same grid as  `inputs` (sequence length is `context_length`),
            but may contain missing values (`NaN`s) at arbitrary instants.
            Can be one of:

            * A multi-dimensional array-like (`torch.Tensor` or `np.ndarray`).
            If 1D, the array has shape `(context_length,)` (single covariate).
            If 2D, the array has shape `(batch, context_length)` (single covariate).
            If 3D, the array has shape `(batch, context_length, num_covariates)` with `num_covariates >= 1`.
            If 4D, the array has shape `(batch, num_covariates, context_length, 1)`.
            
            * A list of array-likes (`torch.Tensor` or `np.ndarray`). Each element mutli-dimensional.
            If 1D, the array has shape `(context_length,)` (single covariate).
            If 2D, the array has shape `(context_length, num_covariates)` with `num_covariates >= 1`.
            If 3D, the array has shape `(context_length, num_covariates, 1)`.

        batch_size : int
            The batch size used for prediction.

        quantile_levels : List[float]
            Quantile levels to compute, by default [0.1, 0.2, ..., 0.9].
            Must be a subset of [0.01, 0.02, ..., 0.99].
        
        denormalize : bool
            Whether to return z-normalized values (`False`) or denormalized values in data space (`True`).
        
        point_estimator : Literal['mean', 'median']:
            Set pointwise estimator as the `mean` of all quantiles or as the 0.5 quantile (`'median'`).
        
        allow_auto_complete : bool
            Allow imputation of the missing covariates, if any, and use the reconstructed covariates
            to impute the target time series.

        replace_by_gt : bool
            The method always reconstructs the whole time series, incl. the available observation.
            However, if this arg is set to `True`, reconstructed values are replaced by the ground truth,
            when available.
        
        squeeze_output : bool
            If `True` squeeze all unit dims in the outputs.

        Returns
        -------
        mean : torch.Tensor or List[torch.Tensor]
            A batched torch Tensor or a list of torch Tensors containing containing the pointwise reconstructions.
            If Tensor, the output shape is `(batch, num_variates, context_length, 1)`, otherwise
            each element of the list has shape `(num_variates, context_length, 1)`.

        quantiles : torch.Tensor or List[torch.Tensor]
            A batched torch Tensor or a list of torch Tensors containing quantile forecasts.
            If Tensor, the output shape is `(batch, num_variates, context_length, len(quantile_levels))`, otherwise
            each element of the list has shape `(num_variates, context_length, len(quantile_levels))`.
        """

        return self._predict_main(
            pred_fn             = self._rollout_i,
            inputs              = inputs,
            covars              = covars,
            batch_size          = batch_size,
            quantile_levels     = quantile_levels,
            denormalize         = denormalize,
            point_estimator     = point_estimator,
            squeeze_output      = squeeze_output,
            allow_auto_complete = allow_auto_complete,
            replace_by_gt       = replace_by_gt,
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
        allow_auto_complete: bool = False,
        allow_covar_forecast: bool = False,
        context_length: int | None = None,
        preserve_batches: bool = False,
    ) -> List[torch.Tensor] | torch.Tensor:
        """Execute `run_batch_fn` across ragged lists (bucketed) or uniform tensors (`batchify`).

        Parameters
        ----------
        inputs : List[torch.Tensor] or torch.Tensor
            Standardized targets from `adapt_inputs`.
        covars : List[torch.Tensor] or torch.Tensor or None
            Standardized covariates aligned with `inputs`.
        num_var : int
            Number of target variates folded into the batch dimension.
        batch_size : int
            Maximum batch size per forward pass.
        run_batch_fn : Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]
            Per-batch inference callback returning a CPU tensor of shape `(bs, T, D)`.
        prediction_length : int, default=0
            Forecast horizon length (0 for imputation).
        allow_auto_complete : bool, default=False
            Whether missing values may be imputed recursively.
        allow_covar_forecast : bool, default=False
            Whether past-only covariates may be forecasted recursively.
        context_length : int, optional
            Optional maximum lookback length for forecasting.
        preserve_batches : bool, default=False
            If True, skip cross-sample bucketing for ragged list inputs.

        Returns
        -------
        outputs : List[torch.Tensor] or torch.Tensor
            List of `(num_var, T, D)` tensors for ragged inputs, or `(B, num_var, T, D)` tensor.
        """
        if isinstance(inputs, list):
            return self._run_bucketed_list(
                inputs               = inputs,
                covars               = covars if isinstance(covars, list) else None,
                batch_size           = batch_size,
                prediction_length    = prediction_length,
                allow_auto_complete  = allow_auto_complete,
                allow_covar_forecast = allow_covar_forecast,
                context_length       = context_length,
                run_batch_fn         = run_batch_fn,
                preserve_batches     = preserve_batches,
            )

        batch_outs = [
            run_batch_fn(series_ctx, covar_ctx)
            for series_ctx, covar_ctx in zip(
                batchify(inputs, batch_size=batch_size, device=self.device),
                batchify(covars, batch_size=batch_size, device=self.device, batch_len=len(inputs)),
            )
            if isinstance(series_ctx, torch.Tensor)
        ]
        return rearrange(torch.cat(batch_outs, 0), '(b c) t d -> b c t d', c=num_var)

    def _run_bucketed_list(
        self,
        inputs: List[torch.Tensor],
        covars: List[torch.Tensor] | None,
        batch_size: int,
        prediction_length: int,
        allow_auto_complete: bool,
        allow_covar_forecast: bool,
        context_length: int | None,
        run_batch_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
        preserve_batches: bool = False,
    ) -> List[torch.Tensor]:
        """Group variable-length series by effective shape into GPU mini-batches, preserving order.

        Keep each list element's variates together. Missing-value preparation and
        recursive covariate inference must see the original batch for that element.
        """
        if preserve_batches:
            return [
                run_batch_fn(series.to(self.device), covars[idx].to(self.device) if covars is not None else None)
                for idx, series in enumerate(inputs)
            ]

        effective_ctx: int | None = None
        if prediction_length > 0 and not allow_auto_complete:
            effective_ctx = (
                self.max_context_length
                if context_length is None
                else min(self.max_context_length, context_length)
            )

        buckets: dict[tuple, list[tuple[int, torch.Tensor, torch.Tensor | None]]] = defaultdict(list)
        results: dict[int, torch.Tensor] = {}
        for idx, series_i in enumerate(inputs):
            cov_i = covars[idx] if covars is not None else None
            orig_t = series_i.shape[1]
            covar_t = cov_i.shape[2] if cov_i is not None else 0
            if cov_i is not None and prediction_length > 0:
                self._validate_forecast_covariate_length(covar_t, orig_t, prediction_length)

            uses_recursive_covar_inference = allow_auto_complete or (
                allow_covar_forecast and covar_t == orig_t
            )
            if cov_i is not None and uses_recursive_covar_inference and torch.isnan(cov_i).any():
                results[idx] = run_batch_fn(series_i.to(self.device), cov_i.to(self.device))
                continue

            if effective_ctx is not None and series_i.shape[1] > effective_ctx:
                series_i = series_i[:, -effective_ctx:, :]
                if cov_i is not None:
                    covar_t = effective_ctx + (covar_t - orig_t)
                    cov_i = cov_i[:, :, -covar_t:, :]

            if torch.isnan(series_i).any():
                results[idx] = run_batch_fn(
                    series_i.to(self.device), cov_i.to(self.device) if cov_i is not None else None
                )
                continue

            key = (series_i.shape[1], series_i.device, covar_t, cov_i.device if cov_i is not None else None)
            buckets[key].append((idx, series_i, cov_i))

        num_var = inputs[0].shape[0]
        items_per_batch = max(1, batch_size // num_var)
        for items in buckets.values():
            for start in range(0, len(items), items_per_batch):
                chunk = items[start:start + items_per_batch]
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
        pred_fn: Callable,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | np.ndarray | None = None,
        prediction_length: int = 0,
        batch_size: int = 64,
        quantile_levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        denormalize: bool = False,
        point_estimator: Literal['mean', 'median'] = 'mean',
        squeeze_output: bool = True,
        **kwargs
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """
        Inference pass of TS-ICL.

        Parameters
        ----------
        inputs
            Available context values either as a tensor or a list of tensors.

        covars
            The optional covariates available to help forecasting or imputing `inputs`.
        
        prediction_length : int
            Queried horizon length (forecasting only).
        
        batch_size : int
            Max batch size to process the inputs.
        
        quantile_levels : Sequence[float]
            List of quantiles to fetch.
        
        denormalize : bool
            Whether to undo z-normalization after predicting.
        
        point_estimator : Literal['mean', 'median']:
            Set pointwise estimator as the `mean` of all quantiles or as the 0.5 quantile (`'median'`).
            
        Returns
        -------
        point_forecast : torch.Tensor or List[torch.Tensor]
            Forecasts or imputed values as tensors of shape `(bs, num_variates, seq_len, 1)`.
        
        quantiles : torch.Tensor or List[torch.Tensor]
            Estimated quantiles as tensors of shape `(bs, num_variates, seq_len, num_quantiles)`.
        """

        # 0/3 INITIALIZE PIPELINE

        quantile_indices = self._get_quantile_indices(quantile_levels)
        estimator = self._get_point_estimator(point_estimator, quantile_indices, quantile_levels)

        # 1/3 INPUT ADAPTER

        self._validate_batch_size(batch_size)

        inputs, covars, num_var = adapt_inputs(
            inputs            = inputs,
            covars            = covars,
            prediction_length = prediction_length if prediction_length > 0 else None,
        )

        # 2/3 RUN BATCH-WISE INFERENCE

        def _predict_one_batch(series_ctx: torch.Tensor, covar_ctx: torch.Tensor | None) -> torch.Tensor:
            yhat = pred_fn(
                series_c          = series_ctx,
                covariates        = covar_ctx,
                prediction_length = prediction_length,
                denormalize       = denormalize,
                **kwargs,
            )  # (b, t, num_quantiles)
            return yhat[..., quantile_indices].cpu().detach()

        # 3/3 COLLECT FORECASTS

        quantiles = self._run_batched(
            inputs               = inputs,
            covars               = covars,
            num_var              = num_var,
            batch_size           = batch_size,
            run_batch_fn         = _predict_one_batch,
            prediction_length    = prediction_length,
            allow_auto_complete  = kwargs.get('allow_auto_complete', False),
            allow_covar_forecast = kwargs.get('allow_covar_forecast', False),
            context_length       = kwargs.get('context_length'),
            preserve_batches     = not denormalize or prediction_length > self.max_target_length,
        )
        point_forecast = (
            [estimator(x) for x in quantiles] if isinstance(quantiles, list) else estimator(quantiles)
        )

        # safety check:
        expected_len = len(inputs) if isinstance(inputs, list) else len(inputs) // num_var
        assert len(quantiles) == expected_len

        if squeeze_output:
            point_forecast = point_forecast.squeeze() if isinstance(point_forecast, torch.Tensor) else [x.squeeze() for x in point_forecast]
            quantiles      = quantiles.squeeze() if isinstance(quantiles, torch.Tensor) else [x.squeeze() for x in quantiles]
        
        return point_forecast, quantiles

    def _rollout_f(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        prediction_length: int,
        denormalize: bool,
        allow_auto_complete: bool = False,
        allow_covar_forecast: bool = False,
        context_length: int | None = None,
    ) -> torch.Tensor:
        """Forecasting rollout wrapper.

        Runs a single forward pass when `prediction_length <= max_target_length`, or
        autoregressively rolls out chunks of `max_target_length` using predicted means
        to extend the context (and slicing/padding covariates accordingly).

        Returns
        -------
        yhat : torch.Tensor
            Estimated quantiles of shape `(bs, prediction_length, Q)`
        """
        
        if prediction_length > self.max_target_length:
            
            # series_c (bs, T, 1)
            # covariates (bs, C, T_cov, 1)

            n_rollouts = prediction_length // self.max_target_length + int(prediction_length % self.max_target_length > 0)
            yhat = []

            covar_on_future = False
            covariates_ii = None
            if isinstance(covariates, torch.Tensor):

                covar_len = covariates.shape[-2]
                self._validate_forecast_covariate_length(covar_len, series_c.shape[-2], prediction_length)

                # determine whether the covariates are past-only or fully-observed:
                covar_on_future = covar_len > series_c.shape[-2]
                
                covar_past    = covariates[...,:series_c.shape[-2],:]
                covar_horizon = covariates[...,series_c.shape[-2]:,:] if covar_on_future else \
                    torch.full((*covariates.shape[:-2], prediction_length, 1), torch.nan, device=covariates.device, dtype=covariates.dtype)

            for ii in range(n_rollouts):

                # get prediction length and horizon offset for this rollout step.
                # pred_len is max_target_length for every step except the last, which
                # takes the remaining horizon; start is the fixed-stride offset into
                # the (unchanging) covar_horizon window.
                start = ii * self.max_target_length
                pred_len = (prediction_length - start) if ii == (n_rollouts - 1) else self.max_target_length

                # update covariates:
                if isinstance(covariates, torch.Tensor):
                    covariates_ii = torch.cat([
                        covar_past,
                        covar_horizon[...,start:start+pred_len,:]
                    ], dim=-2) if covar_on_future else covar_past

                yhat_ii = self._run_forward(
                    series_c             = series_c,
                    covariates           = covariates_ii,
                    prediction_length    = pred_len,
                    setting              = 'forecasting',
                    denormalize          = True,
                    save_scaler          = (ii==0),
                    allow_auto_complete  = allow_auto_complete,
                    allow_covar_forecast = allow_covar_forecast,
                    context_length       = context_length,
                )

                yhat.append(yhat_ii)

                # update context:
                series_c = torch.cat([
                    series_c,                          # (bs, t_in, 1)
                    yhat_ii.mean(dim=-1, keepdim=True) # (bs, t_mis, 1)
                ], dim = 1)

                # update covariates:
                if isinstance(covariates_ii, torch.Tensor):
                    covar_past = torch.cat([
                        covar_past,
                        covar_horizon[...,start:start+pred_len,:]
                    ], dim = -2)

            
            # stack forecasts: 
            yhat = torch.cat(yhat, dim=1) # (bs, t, q)
            if not denormalize:
                yhat = self.scaler.transform(yhat)

        else:

            yhat = self._run_forward(
                series_c             = series_c,
                covariates           = covariates,
                prediction_length    = prediction_length,
                setting              = 'forecasting',
                denormalize          = denormalize,
                save_scaler          = not denormalize,
                allow_auto_complete  = allow_auto_complete,
                allow_covar_forecast = allow_covar_forecast,
                context_length       = context_length,
            )
            
        return yhat

    def _rollout_i(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        denormalize: bool,
        prediction_length: int = 0,
        allow_auto_complete: bool = False,
        replace_by_gt: bool = False
    ) -> torch.Tensor:
        """Imputation wrapper.

        Validates that the input fits within `max_context_length` and runs a single
        imputation forward pass over the full series grid.

        Returns
        -------
        yhat : torch.Tensor
            Estimated quantiles of shape `(bs, seq_len, Q)`
        """
        
        context_length = series_c.shape[1]

        if context_length > self.max_context_length:
            
            raise NotImplementedError(
                f"Imputation supports context windows of maximum length {self.max_context_length}, \
                cannot handle series of len {context_length}. \
                Rollout will be implemented in a future version."
            )

        return self._run_forward(
            series_c            = series_c,
            covariates          = covariates,
            prediction_length   = prediction_length,
            setting             = 'imputation',
            denormalize         = denormalize,
            save_scaler         = not denormalize,
            allow_auto_complete = allow_auto_complete,
            replace_by_gt       = replace_by_gt,
        )
            
    def _run_forward(
        self,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        prediction_length: int | None,
        setting: Literal['imputation', 'forecasting'],
        denormalize: bool,
        save_scaler: bool,
        return_latent_only: bool = False,
        allow_auto_complete: bool = False,
        allow_covar_forecast: bool = False,
        context_length: int | None = None,
        replace_by_gt: bool = False,
    ) -> torch.Tensor:
        """Build task-specific context/target tensors and run one TS-ICL forward pass."""
        
        if setting not in ['imputation', 'forecasting']:
            raise ValueError(
                f"Arg setting should either be 'imputation' or 'forecasting', received '{setting}' instead"
            )

        assert series_c.ndim == 3
        assert series_c.shape[-1] == 1

        grid_len = self._grid_len_imputation if setting == 'imputation' else self._grid_len_forecasting
        grid = make_grid(grid_len, num_samples=len(series_c), device=series_c.device)
        
        if setting == 'forecasting':
            if (not isinstance(prediction_length, int)) or prediction_length <= 0:
                raise ValueError(
                    f"Arg `prediction_length` should be a >0 `int`, received {prediction_length} instead"
                )
            processed_inputs = self._get_context_target_coords_f(
                grid                 = grid,
                series_c             = series_c,
                horizon_len          = prediction_length,
                covariates           = covariates,
                allow_auto_complete  = allow_auto_complete,
                allow_covar_forecast = allow_covar_forecast,
                context_length       = context_length,
            )
        else:
            processed_inputs = self._get_context_target_coords_i(
                grid                = grid,
                series_c            = series_c,
                covariates          = covariates,
                allow_auto_complete = allow_auto_complete,
            )
        
        return self._predict_batch(
            series_c           = processed_inputs['series_c'], # (bs, max_context_len, 1)
            coords_c           = processed_inputs['coords_c'], # (bs, max_context_len, 1)
            coords_t           = processed_inputs['coords_t'], # (bs, query_seq_len, 1)
            covar_c            = processed_inputs.get('covar_c'),
            covar_t            = processed_inputs.get('covar_t'),
            setting            = setting,
            denormalize        = denormalize,
            save_scaler        = save_scaler,
            return_latent_only = return_latent_only,
            observed_values    = series_c if replace_by_gt else None,
        )

    def _predict_batch(
        self,
        series_c: torch.Tensor,
        coords_c: torch.Tensor,
        coords_t: torch.Tensor,
        covar_c: torch.Tensor | None = None,
        covar_t: torch.Tensor | None = None,
        setting: Literal['imputation', 'forecasting'] = 'imputation',
        denormalize: bool = False,
        save_scaler: bool = False,
        return_latent_only: bool = False,
        observed_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one forward of TS-ICL on batched data."""

        # select model, imputer or forecaster (avoid redundant parameter traversal if already on device):
        model = self.imputer if setting == 'imputation' else self.forecaster
        if self._model_devices.get(setting) != series_c.device:
            model.to(series_c.device)
            self._model_devices[setting] = series_c.device

        series_covar = None

        # z-normalize context series (prepare_context_tensors already guarantees no NaNs in series_c):
        scaler = CustomStandardScaler(dim=1, epsilon=1e-5)
        scaler.fit(series_c)
        series_c_norm = scaler.transform(series_c)

        # z-normalize covariate series (fit on target window, transform full sequence in one call):
        if (covar_c is not None) and (covar_t is not None):
            scaler_cov = CustomStandardScaler(dim=-2, epsilon=1e-7)
            scaler_cov.fit(covar_t)
            series_covar = scaler_cov.transform(torch.cat([covar_c, covar_t], dim=-2))

        # build query coords (preserve stride(0) == 0 when all batch items share the same grid):
        if coords_c.shape[0] > 1 and coords_c.stride(0) == 0 and coords_t.stride(0) == 0:
            query_coords = torch.cat([coords_c[:1], coords_t[:1]], dim=1).expand(coords_c.shape[0], -1, -1)
        else:
            query_coords = torch.cat([coords_c, coords_t], dim=1) # [N, T_in+T, 1]

        # get predictions:
        out = model(
            series               = series_c_norm,
            coords               = coords_c,
            target_coords        = query_coords,
            series_covar         = series_covar,
            coords_covar         = query_coords,
            undo_asinh_transform = True,
            return_latent_only   = return_latent_only
        )
        if return_latent_only:
            return out

        quantiles = out

        if save_scaler:
            self.scaler = scaler

        # optionally force available context positions to ground truth (imputation only):
        if observed_values is not None:
            observed_norm = scaler.transform(observed_values).to(quantiles.dtype)
            quantiles = torch.where(observed_values.isnan(), quantiles, observed_norm)
            
        if denormalize:
            quantiles = scaler.inv_transform(quantiles)

        return quantiles

