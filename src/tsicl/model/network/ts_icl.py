from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange

from ..encoder import PerceiverEncoder
from ..icl_learning import ICLearningCrossAttn


class TSICLNetwork(nn.Module):
    """TS-ICL Network: Perceiver encoder followed by a Transformer ICL quantile decoder.

    Parameters
    ----------
    encoder : PerceiverEncoder
        Encodes observed `(series, coords)` (and optional covariates) into localized
        representations at `target_coords`.
    head : ICLearningCrossAttn
        In-context learning Transformer head predicting target quantiles from localized
        encoder representations and observed values.
    apply_asinh_transform : bool, default=False
        If `True`, applies `torch.asinh` to normalized inputs before encoding and
        `torch.sinh` to predicted quantiles when `undo_asinh_transform=True`.
    max_context_len : int, optional
        Maximum historical context length stored in checkpoint Hydra configs.
    max_target_len : int, optional
        Maximum single-pass forecast horizon stored in checkpoint Hydra configs.
    """

    def __init__(
        self,
        encoder: PerceiverEncoder,
        head: ICLearningCrossAttn,
        apply_asinh_transform: bool = False,
        max_context_len: int | None = None,
        max_target_len: int | None = None,
    ):
        super().__init__()

        assert isinstance(encoder, PerceiverEncoder)
        assert isinstance(head, ICLearningCrossAttn)

        self.encoder = encoder
        self.tf_icl = head
        self.to_tf_icl = nn.Linear(self.encoder.out_dim, self.tf_icl.d_model)
        self.apply_asinh_transform = apply_asinh_transform
        self.max_context_len = max_context_len
        self.max_target_len = max_target_len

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
        *,
        covariate_observed: torch.Tensor | None = None,
        covariates_complete: bool | None = None,
    ) -> torch.Tensor:
        """Predict target quantiles or return Perceiver encoder latents.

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
            If `True` (and `apply_asinh_transform=True`), applies `torch.sinh` to the
            predicted quantiles. Set `False` to compute training loss in `asinh` space.
        return_latent_only : bool, default=False
            If `True`, stops after the Perceiver latent processor and returns `(B, L, D_lat)`.
        covariate_observed : torch.Tensor, optional
            Precomputed boolean availability mask `(B, C, T_cov)` for `series_covar`.
            Avoids host-side NaN scans when provided.
        covariates_complete : bool, optional
            Set `True` when `series_covar` is known to have no missing values, avoiding
            completeness checks on the host.

        Returns
        -------
        torch.Tensor
            Predicted quantiles of shape `(B, T_q, nb_quantiles)`, or encoder latents
            of shape `(B, num_latents, hidden_dim)` when `return_latent_only=True`.
        """
        if mask is not None:
            mask = mask.bool().reshape(series.shape[0], series.shape[1])
            series = torch.where(mask.unsqueeze(-1), series, torch.zeros_like(series))

        if self.apply_asinh_transform:
            series = torch.asinh(series)
            if series_covar is not None:
                series_covar = torch.asinh(series_covar)

        # Fuse decoder_cross_attn.to_out + to_tf_icl into a single GEMM when decoder dropout is inactive.
        fuse_proj = (not return_latent_only) and self.encoder.can_fuse_out_proj

        out = self.encoder(
            series=series,
            coords=coords,
            series_covar=series_covar,
            coords_covar=coords_covar,
            mask=mask,
            target_coords=target_coords,
            return_latent_only=return_latent_only,
            out_proj=self.to_tf_icl if fuse_proj else None,
            covariate_observed=covariate_observed,
            covariates_complete=covariates_complete,
        )
        if return_latent_only:
            return out  # (B, num_latents, hidden_dim)

        if fuse_proj:
            localized_latents = out  # already (B, T_ctx + T_q, d_model)
        else:
            localized_latents = self.to_tf_icl(rearrange(out, "b t s d -> b t (s d)"))

        if covariate_observed is not None:
            assert series_covar is not None
            series_covar = series_covar.masked_fill(~covariate_observed.unsqueeze(-1), torch.nan)

        # Keep the ICL residual in the input precision (FP32 for standard inputs).
        out = self.tf_icl(
            R=localized_latents.to(series.dtype),
            y_train=series,
            y_cov=series_covar,
            context_mask=mask,
        )  # (B, T_q, nb_quantiles)

        if undo_asinh_transform and self.apply_asinh_transform:
            out = torch.sinh(out)

        return out
