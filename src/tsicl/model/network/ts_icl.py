from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange

from ..encoder import PerceiverEncoder
from ..icl_learning import ICLearningCrossAttn


class TSICLNetwork(nn.Module):
    """TS-ICL V2 Network: channel-independent Perceiver encoder + 2D factorized ICL quantile decoder.

    Parameters
    ----------
    encoder : PerceiverEncoder
        Encodes each observed channel `(series, coords)` independently into localized
        representations at `target_coords`.
    head : ICLearningCrossAttn
        2D factorized in-context learning Transformer head predicting target quantiles from
        per-channel encoder representations, observed values, and continuous RoPE positions.
    max_context_len : int, optional
        Maximum historical context length stored in checkpoint Hydra configs.
    max_target_len : int, optional
        Maximum single-pass forecast horizon stored in checkpoint Hydra configs.
    detrend_threshold : float, optional
        Conditional linear detrending threshold stored in V2 checkpoints (`0.5` in `tsicl-v2.ckpt`).
    constant_std_to_one : bool, default=False
        Whether constant series use `std = 1.0` instead of `epsilon` during z-normalization.
    """

    def __init__(
        self,
        encoder: PerceiverEncoder,
        head: ICLearningCrossAttn,
        max_context_len: int | None = None,
        max_target_len: int | None = None,
        detrend_threshold: float | None = None,
        constant_std_to_one: bool = False,
    ):
        super().__init__()

        assert isinstance(encoder, PerceiverEncoder)
        assert isinstance(head, ICLearningCrossAttn)

        self.encoder = encoder
        self.tf_icl = head
        self.to_tf_icl = nn.Linear(self.encoder.out_dim, self.tf_icl.d_model)
        self.max_context_len = max_context_len
        self.max_target_len = max_target_len
        self.detrend_threshold = detrend_threshold
        self.constant_std_to_one = constant_std_to_one

    def forward(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        target_coords: torch.Tensor,
        series_covar: Optional[torch.Tensor] = None,
        coords_covar: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        undo_asinh_transform: bool = True,
        return_latent_only: bool = False,
        grid_len: int | None = None,
        target_only: bool = True,
        *,
        covariate_observed: torch.Tensor | None = None,
        covariates_complete: bool | None = None,
    ) -> torch.Tensor:
        """Predict target quantiles or return per-channel Perceiver encoder latents.

        Parameters
        ----------
        series : torch.Tensor
            Normalized context target values of shape `(B, T_ctx, 1)`. Missing entries
            are masked out via `mask`.
        coords : torch.Tensor
            Context timestamps of shape `(B, T_ctx, 1)`.
        target_coords : torch.Tensor
            Combined `[context, query]` timestamps of shape `(B, T_ctx + T_q, 1)`.
        series_covar : torch.Tensor, optional
            Normalized covariates of shape `(B, C, T_cov, 1)` where `T_cov == T_ctx`
            (past-only) or `T_cov == T_ctx + T_q` (known-future / mixed). May contain `NaN`s.
        coords_covar : torch.Tensor, optional
            Timestamps aligned with `series_covar` of shape `(B, T_cov, 1)`.
        mask : torch.Tensor, optional
            Boolean observation mask of shape `(B, T_ctx)` where `True` marks observed
            context points and `False` masks out missing/padded positions end-to-end.
        undo_asinh_transform : bool, default=True
            If `True`, applies `torch.sinh` to the predicted quantiles to invert the
            input `asinh` compression. Set `False` to compute training loss in `asinh` space.
        return_latent_only : bool, default=False
            If `True`, stops after the Perceiver latent processor and returns `(B, C, L, D_lat)`.
        grid_len : int, optional
            Total time-grid length used to scale normalized `target_coords` into continuous
            RoPE positions `pos = target_coords * grid_len`. Required when `tf_icl.use_rope=True`.
        covariate_observed : torch.Tensor, optional
            Precomputed boolean availability mask `(B, C, T_cov)` for `series_covar`.
        covariates_complete : bool, optional
            Set `True` when `series_covar` is known to have no missing values.

        Returns
        -------
        torch.Tensor
            Predicted quantiles of shape `(B, T_q, nb_quantiles)`, or encoder latents
            of shape `(B, C, num_latents, hidden_dim)` when `return_latent_only=True`.
        """
        if mask is not None:
            mask = mask.bool().reshape(series.shape[0], series.shape[1])
            series = torch.where(mask.unsqueeze(-1), series, torch.zeros_like(series))

        # Compress heavy tails with asinh before encoding (inverted by sinh on output):
        series = torch.asinh(series)
        if series_covar is not None:
            series_covar = torch.asinh(series_covar)

        out = self.encoder(
            series=series,
            coords=coords,
            series_covar=series_covar,
            coords_covar=coords_covar,
            mask=mask,
            target_coords=target_coords,
            return_latent_only=return_latent_only,
            covariate_observed=covariate_observed,
            covariates_complete=covariates_complete,
        )
        if return_latent_only:
            return out  # (B, C, num_latents, hidden_dim)

        localized_latents = self.to_tf_icl(rearrange(out, "... s d -> ... (s d)"))
        if localized_latents.ndim == 4 and localized_latents.shape[1] == 1:
            localized_latents = localized_latents[:, 0]

        if covariate_observed is not None:
            assert series_covar is not None
            series_covar = series_covar.masked_fill(~covariate_observed.unsqueeze(-1), torch.nan)

        pos: torch.Tensor | None = None
        if self.tf_icl.use_rope:
            if not isinstance(grid_len, int):
                raise ValueError("RoPE positional encoding requires providing `grid_len` as an int.")
            # Preserve batch-broadcast stride(0) == 0 so RoPE cos/sin are computed once per batch:
            if target_coords.shape[0] > 1 and target_coords.stride(0) == 0:
                pos = (target_coords[:1] * float(grid_len)).expand_as(target_coords)
            else:
                pos = target_coords * float(grid_len)

        # Keep the ICL residual in the input precision (FP32 for standard inputs).
        out = self.tf_icl(
            R=localized_latents.to(series.dtype),
            y_train=series,
            y_cov=series_covar,
            context_mask=mask,
            pos=pos,
            target_only=target_only,
        )  # (B, T_q, nb_quantiles) or (B, T_ctx + T_q, nb_quantiles) when target_only=False

        if undo_asinh_transform:
            out = torch.sinh(out)

        return out
