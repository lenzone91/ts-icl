from typing import Optional, Tuple

import torch
import torch.nn as nn
from einops import rearrange

from ..encoder import PerceiverEncoder
from ..icl_learning import ICLearningCrossAttn


class TSICLNetwork(nn.Module):
    """ TS-ICL Network: Perceiver-based encoder + Transformer ICL decoder."""

    def __init__(
        self,
        encoder: PerceiverEncoder,
        head: ICLearningCrossAttn,
        apply_asinh_transform: bool = False,
        *args, **kwargs
    ):        
        super().__init__()

        self.encoder = encoder
        assert isinstance(self.encoder, PerceiverEncoder)

        self.tf_icl = head
        assert isinstance(self.tf_icl, ICLearningCrossAttn)

        self.to_tf_icl = nn.Linear(self.encoder.out_dim, self.tf_icl.d_model)
        self.apply_asinh_transform = apply_asinh_transform
        
    def _prepare_inputs(
        self,
        series: torch.Tensor,
        series_covar: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        
        if self.apply_asinh_transform:
            series = torch.asinh(series)
            if series_covar is not None:
                series_covar = torch.asinh(series_covar)
        
        return series, series_covar
    
    def _prepare_outputs(
        self,
        series: torch.Tensor
    ) -> torch.Tensor:
        
        if self.apply_asinh_transform:
            series = torch.sinh(series)
        
        return series
    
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
        """Predict quantiles or return the encoder latents.

        A boolean `covariate_observed` tensor of shape (B, C, T) marks available
        covariate values. Alternatively, set `covariates_complete=True` for inputs
        known to contain no missing covariates. Both avoid checking completeness
        on the host. By default, availability is inferred from NaNs.
        """
        if mask is not None:
            mask = mask.bool().reshape(series.shape[0], series.shape[1])
            series = torch.where(mask.unsqueeze(-1), series, torch.zeros_like(series))

        # prepare inputs (asinh transform, etc.):
        series, series_covar = self._prepare_inputs(series, series_covar)

        # Fuse decoder_cross_attn.to_out + to_tf_icl into a single GEMM when dropout is inactive
        dec_stochastic = self.training and getattr(self.encoder.decoder_cross_attn.fn, "dropout", 0.0) > 0.0
        fuse_proj = (not return_latent_only) and (not dec_stochastic)

        # encode:
        out = self.encoder(
                series             = series,
                coords             = coords,
                series_covar       = series_covar,
                coords_covar       = coords_covar,
                mask               = mask,
                target_coords      = target_coords,
                return_latent_only = return_latent_only,
                out_proj           = self.to_tf_icl if fuse_proj else None,
                covariate_observed = covariate_observed,
                covariates_complete = covariates_complete,
            )
        
        if return_latent_only:
            latents = out
            assert isinstance(latents, torch.Tensor)
            return latents # (bs, num_tokens, hidden_dim)
        
        if fuse_proj:
            localized_latents = out # already (bs, seq_len, d_model)
        else:
            # localized_latents -> (bs, seq_len, num_bandwidth, pos_embed_dim)
            localized_latents = rearrange(out, 'b t s d -> b t (s d)')
            localized_latents = self.to_tf_icl(localized_latents) # (bs, seq_len, d_model)

        # Keep the ICL residual in the input precision (FP32 for standard inputs).
        if covariate_observed is not None:
            assert series_covar is not None
            series_covar = series_covar.masked_fill(~covariate_observed.unsqueeze(-1), torch.nan)
        out = self.tf_icl(
            R            = localized_latents.to(series.dtype), # (bs, seq_len, d_model)
            y_train      = series,            # (bs, context_len, 1)
            y_cov        = series_covar,
            context_mask = mask,
        )                                # --> (bs, seq_len - context_len, 1)

        if undo_asinh_transform:
            out = self._prepare_outputs(out) # (bs, seq_len - context_len, 1)

        return out
