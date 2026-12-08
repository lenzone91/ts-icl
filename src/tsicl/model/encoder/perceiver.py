from typing import Sequence, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from .blocks import (
    Attention,
    CrossAttention,
    FeedForward,
    PreNorm,
    PreNormCross,
)
from .blocks.rank2_xattn import val_xattn_rank2_irregular, val_xattn_rank2_shared
from .nerf import MultiScaleNeRFEncoding, NeRFEncoding

# ACKNOWLEDGEMENT: code adapted from Aroma implementation https://github.com/LouisSerrano/aroma,
# itself adapted from perceiver implementation by lucidrains


class PerceiverEncoder(nn.Module):
    """Channel-independent Perceiver time-series encoder with multi-scale Fourier decoding (TS-ICL V2).

    Compresses each channel's observed `(series, coords)` (target and optional covariates)
    independently into `num_latents` latent tokens via geometry + value cross-attention,
    refines latents with weight-shared self-attention, and decodes localized per-channel
    features at `target_coords` using multi-scale Fourier queries + optional learned frequency tokens.

    Parameters
    ----------
    num_latents : int, default=64
        Number of learnable latent tokens (`M`).
    hidden_dim : int, default=64
        Hidden dimension of latent tokens during encoding and processing.
    latent_dim : int, default=16
        Bottleneck dimension (`mean_fc` -> `lift_z`) before latent self-attention.
    depth : int, default=3
        Number of weight-shared passes in each latent self-attention stage (`layers_before_mixing`
        and `layers_after_mixing`).
    latent_heads : int, default=8
        Number of attention heads in latent self-attention.
    latent_dim_head : int, default=64
        Per-head dimension in latent self-attention.
    cross_heads : int, default=8
        Number of attention heads in geometry, value, and decoder cross-attention.
    cross_dim_head : int, default=64
        Per-head dimension in cross-attention blocks.
    max_pos_encoding_freq : int, default=4
        Maximum log2 frequency for the encoder NeRF positional encoding.
    num_freq : int, default=12
        Number of frequencies per scale for encoder and decoder Fourier embeddings.
    scales : Sequence[int], default=(3, 4, 5)
        Log2 frequency bounds for each band of the multi-scale decoder queries.
    mlp_feature_dim : int, default=16
        Output feature dimension per scale from `decoder_cross_attn` (`out_dim = len(scales) * mlp_feature_dim`).
    perc_freq_tokens : float, default=0.0
        Fraction of `num_freq` appended as learnable frequency tokens per scale to decoder queries.
    """

    @staticmethod
    def _cross_block(
        query_dim: int,
        key_dim: int,
        value_dim: int,
        heads: int,
        dim_head: int,
        norm_kv: bool = True,
    ) -> nn.ModuleList:
        """Build a `[PreNorm(CrossAttention), PreNorm(FeedForward)]` Transformer block."""
        attn = CrossAttention(
            query_dim=query_dim,
            key_dim=key_dim,
            value_dim=value_dim,
            heads=heads,
            dim_head=dim_head,
        )
        norm_attn: nn.Module = (
            PreNormCross(query_dim, attn, k_dim=key_dim, v_dim=value_dim)
            if norm_kv
            else PreNorm(query_dim, attn)
        )
        return nn.ModuleList([norm_attn, PreNorm(query_dim, FeedForward(query_dim))])

    @staticmethod
    def _self_block(dim: int, heads: int, dim_head: int) -> nn.ModuleList:
        """Build a `[PreNorm(Attention), PreNorm(FeedForward)]` Transformer block."""
        return nn.ModuleList([
            PreNorm(dim, Attention(query_dim=dim, heads=heads, dim_head=dim_head)),
            PreNorm(dim, FeedForward(dim)),
        ])

    def __init__(
        self,
        num_latents: int = 64,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        depth: int = 3,
        latent_heads: int = 8,
        latent_dim_head: int = 64,
        cross_heads: int = 8,
        cross_dim_head: int = 64,
        max_pos_encoding_freq: int = 4,
        num_freq: int = 12,
        scales: Sequence[int] = (3, 4, 5),
        mlp_feature_dim: int = 16,
        perc_freq_tokens: float = 0.0,
    ):
        super().__init__()

        self.depth = depth
        self.num_latents = num_latents

        # 1. Input encoders (timestamps via NeRF, scalar values via Linear) and learnable latents:
        self.pos_encoding = NeRFEncoding(num_freq=num_freq, max_freq_log2=max_pos_encoding_freq)
        key_dim = self.pos_encoding.out_dim
        self.latents = nn.Parameter(torch.empty(num_latents, hidden_dim))
        nn.init.trunc_normal_(self.latents, std=0.02)
        self.lift_values = nn.Linear(1, hidden_dim)

        # 2. Geometry & value cross-attention encoders:
        self.cross_attend_geo = self._cross_block(hidden_dim, key_dim, key_dim, cross_heads, cross_dim_head)
        self.cross_attend_blocks = self._cross_block(hidden_dim, key_dim, hidden_dim, cross_heads, cross_dim_head)

        # 3. Weight-shared latent processor (channel-independent self-attention):
        shared_latent_block = self._self_block(hidden_dim, latent_heads, latent_dim_head)
        self.layers_before_mixing = nn.ModuleList([shared_latent_block for _ in range(depth)])
        self.layers_after_mixing = nn.ModuleList([shared_latent_block for _ in range(depth)])

        # 4. Multi-scale cross-attention decoder (+ optional learnable frequency tokens):
        self.pos_query = MultiScaleNeRFEncoding(
            num_freqs_per_scale=num_freq,
            scales=scales,
            perc_freq_tokens=perc_freq_tokens,
        )
        queries_dim = self.pos_query.out_dim_per_scale
        if self.pos_query.add_freq_tokens:
            self.freq_tokens = nn.Parameter(
                torch.empty(len(scales) * self.pos_query.num_tokens_per_scale * 2)
            )
            nn.init.trunc_normal_(self.freq_tokens, std=0.02)

        self.decoder_cross_attn = PreNorm(
            queries_dim,
            Attention(
                query_dim=queries_dim,
                context_dim=hidden_dim,
                out_dim=mlp_feature_dim,
                heads=cross_heads,
                dim_head=cross_dim_head,
            ),
            context_dim=hidden_dim,
        )

        # 5. Latent bottleneck projections:
        self.mean_fc = nn.Linear(hidden_dim, latent_dim)
        self.lift_z = nn.Linear(latent_dim, hidden_dim)

        self.out_dim = len(scales) * mlp_feature_dim
        self._bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self._process_latents_fn = self._process_latents

    def _process_latents(self, x: torch.Tensor) -> torch.Tensor:
        """Process channel-independent latent tokens: bottleneck + weight-shared self-attention.

        Parameters
        ----------
        x : torch.Tensor
            Encoded latent tokens for target + covariates of shape `(B * C, M, hidden_dim)`.

        Returns
        -------
        torch.Tensor
            Processed per-channel latent tokens of shape `(B * C, M, hidden_dim)`.
        """
        # Bottleneck compression (hidden_dim -> latent_dim -> hidden_dim):
        x = self.lift_z(self.mean_fc(x))

        # Weight-shared self-attention passes across the M latent slots of each channel:
        for block in self.layers_before_mixing:
            attn, ff = cast(nn.ModuleList, block)
            x = attn(x) + x
            x = ff(x) + x

        for block in self.layers_after_mixing:
            attn, ff = cast(nn.ModuleList, block)
            x = attn(x) + x
            x = ff(x) + x

        return x

    def _pad(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        series_covar: torch.Tensor,
        coords_covar: torch.Tensor,
        mask: torch.Tensor | None,
        covariate_observed: torch.Tensor | None,
        covariates_complete: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Align target and covariate sequence lengths by zero-padding the shorter side and merging masks."""
        bs, seq_len = series.shape[0], series.shape[1]
        missing_len = series_covar.shape[2] - seq_len
        series_covar = torch.nan_to_num(series_covar, nan=0.0)

        if missing_len != 0 or not covariates_complete or mask is not None:
            mask_covar = (
                covariate_observed
                if covariate_observed is not None
                else torch.ones_like(series_covar[..., 0], dtype=torch.bool)
            )
            mask_series = (
                mask.bool().reshape(bs, 1, seq_len)
                if mask is not None
                else torch.ones(bs, 1, seq_len, device=series.device, dtype=torch.bool)
            )
            if missing_len > 0:
                mask_series = F.pad(mask_series, (0, missing_len), value=False)
                series = F.pad(series, (0, 0, 0, missing_len))
                coords = F.pad(coords, (0, 0, 0, missing_len))
            elif missing_len < 0:
                pad_len = -missing_len
                mask_covar = F.pad(mask_covar, (0, pad_len), value=False)
                series_covar = F.pad(series_covar, (0, 0, 0, pad_len))
                coords_covar = F.pad(coords_covar, (0, 0, 0, pad_len))
            mask = torch.cat([mask_series, mask_covar], dim=1)  # (B, C, seq_len)

        assert series.shape[1] == series_covar.shape[2] == coords.shape[1] == coords_covar.shape[2]
        return series, coords, series_covar, coords_covar, mask

    def _prepare_channels(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        series_covar: torch.Tensor | None,
        coords_covar: torch.Tensor | None,
        mask: torch.Tensor | None,
        covariate_observed: torch.Tensor | None,
        covariates_complete: bool | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        int,
        bool,
    ]:
        """Stack target and optional covariates into `(B * C, T, 1)` and detect shared-grid fast-path eligibility.

        Returns `(series_all, coords_all, unique_coords, mask, mask_shared, c, can_share_geo)`.
        """
        if series_covar is None:
            if covariate_observed is not None or covariates_complete is not None:
                raise ValueError("Covariate availability requires series_covar")
            b, t = series.shape[0], series.shape[1]
            shared_coords = (b > 1) and (coords.stride(0) == 0)
            unique_coords = coords[:1] if shared_coords else None
            if mask is not None:
                mask = mask.bool().reshape(b, t)
            can_share_geo = shared_coords and (mask is None)
            return series, coords, unique_coords, mask, None, 1, can_share_geo

        assert coords_covar is not None
        b, c_cov = series.shape[0], series_covar.shape[1]
        c = 1 + c_cov
        shared_coords = (
            ((b == 1) or (coords.stride(0) == 0))
            and ((b == 1) or (coords_covar.stride(0) == 0))
            and ((coords_covar.ndim == 3) or (c_cov == 1) or (coords_covar.stride(1) == 0))
        )
        if coords_covar.ndim == 3:
            coords_covar = coords_covar.unsqueeze(1).expand(-1, c_cov, -1, -1)

        if covariate_observed is not None:
            if (
                covariate_observed.shape != series_covar.shape[:-1]
                or covariate_observed.dtype != torch.bool
                or covariate_observed.device != series_covar.device
            ):
                raise ValueError("covariate_observed must be a boolean (B, C, T) tensor on the covariate device")
            if covariates_complete:
                raise ValueError("Pass either covariate_observed or covariates_complete=True")
            series_covar = series_covar.masked_fill(~covariate_observed.unsqueeze(-1), 0.0)
            covariates_complete = False
        elif covariates_complete is not True:
            covariate_observed = ~series_covar[..., 0].isnan()
            if covariates_complete is None:
                covariates_complete = bool(covariate_observed.all())

        all_covar_observed = covariates_complete is True
        can_share_geo = shared_coords and (mask is None) and all_covar_observed

        series, coords, series_covar, coords_covar, mask_3d = self._pad(
            series=series,
            coords=coords,
            series_covar=series_covar,
            coords_covar=coords_covar,
            mask=mask,
            covariate_observed=covariate_observed,
            covariates_complete=all_covar_observed,
        )
        unique_coords = torch.cat([coords[:1], coords_covar[:1, 0]], dim=0) if shared_coords else None
        series_all = rearrange(torch.cat([series.unsqueeze(1), series_covar], dim=1), "b c t 1 -> (b c) t 1")
        coords_all = rearrange(torch.cat([coords.unsqueeze(1), coords_covar], dim=1), "b c t 1 -> (b c) t 1")
        mask_flat = rearrange(mask_3d, "b c t -> (b c) t") if mask_3d is not None else None
        mask_shared = (
            torch.stack([mask_3d[0, 0], mask_3d[0, 1]], dim=0)
            if (can_share_geo and mask_3d is not None)
            else None
        )
        return series_all, coords_all, unique_coords, mask_flat, mask_shared, c, can_share_geo

    def forward(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        series_covar: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        target_coords: torch.Tensor | None = None,
        return_latent_only: bool = False,
        covariate_observed: torch.Tensor | None = None,
        covariates_complete: bool | None = None,
    ) -> torch.Tensor:
        """Encode observed series/covariates into latents and decode localized features at `target_coords`.

        Parameters
        ----------
        series : torch.Tensor
            Observed target context values of shape `(B, T_ctx, 1)`.
        coords : torch.Tensor
            Context timestamps of shape `(B, T_ctx, 1)`.
        series_covar : torch.Tensor, optional
            Covariate values of shape `(B, C_cov, T_cov, 1)`. May contain `NaN`s
            and have `T_cov != T_ctx` (aligned internally via `_pad`).
        coords_covar : torch.Tensor, optional
            Covariate timestamps of shape `(B, T_cov, 1)` or `(B, C_cov, T_cov, 1)`.
            Required when `series_covar` is provided.
        mask : torch.Tensor, optional
            Boolean observation mask for `series` of shape `(B, T_ctx)` (or `(B, T_ctx, 1)`),
            where `True` marks observed points and `False` masks out missing/padded positions.
        target_coords : torch.Tensor, optional
            Timestamps at which to decode localized features, of shape `(B, T_out, 1)`.
            Defaults to `coords` when `None`.
        return_latent_only : bool, default=False
            If `True`, skip the decoder cross-attention and return the processed latent tokens.
        covariate_observed : torch.Tensor, optional
            Precomputed boolean availability mask `(B, C_cov, T_cov)` for `series_covar`.
            Mutually exclusive with `covariates_complete=True`; avoids host-side NaN checks.
        covariates_complete : bool, optional
            Set `True` when `series_covar` is guaranteed to have no missing values, enabling the
            shared-grid fast path without a host-device completeness sync.

        Returns
        -------
        torch.Tensor
            `(B, C, num_latents, hidden_dim)` if `return_latent_only=True`, otherwise
            `(B, C, T_out, len(scales), mlp_feature_dim)` where `C = 1 + C_cov`.
        """
        # Temporal attention gradients are sensitive to BF16 rounding of the encoded grid.
        use_bf16 = series.device.type == "cuda" and self._bf16_supported and not self.training
        b = series.shape[0]

        # Stack [target, covariates] into (B * C, T, 1) and check if all batch items share the same grid:
        series_all, coords_all, unique_coords, mask, mask_shared, c, can_share_geo = self._prepare_channels(
            series, coords, series_covar, coords_covar, mask, covariate_observed, covariates_complete
        )
        t = series_all.shape[1]

        cross_attn_geo = cast(PreNormCross[CrossAttention], self.cross_attend_geo[0])
        cross_ff_geo = self.cross_attend_geo[1]
        cross_attn = cast(PreNormCross[CrossAttention], self.cross_attend_blocks[0])
        cross_ff = self.cross_attend_blocks[1]

        # Fast-path flags: share geometry on identical grids and use rank-2 value contraction when deterministic.
        geo_stochastic = self.training and cross_attn_geo.fn.dropout > 0.0
        val_stochastic = self.training and cross_attn.fn.dropout > 0.0
        can_rank2_val = not val_stochastic and (cross_attn.fn.to_q.out_features // cross_attn.fn.heads) >= 2
        use_shared = can_share_geo and not geo_stochastic
        use_rank2_shared = use_shared and can_rank2_val

        # Encode timestamps in FP32 for exact Fourier precision (1-2 unique grids on shared path, else B*C):
        k_unique: torch.Tensor | None = None
        k: torch.Tensor | None = None
        if unique_coords is not None:
            k_unique = self.pos_encoding(unique_coords)  # (1, T, D_k) univar or (2, T, D_k) [target, covar]
            if not use_rank2_shared:
                if k_unique.shape[0] == 1:
                    k = k_unique.expand(b, -1, -1)
                else:
                    k_tgt = k_unique[:1].unsqueeze(1).expand(b, 1, -1, -1)
                    k_cov = k_unique[1:].unsqueeze(1).expand(b, c - 1, -1, -1)
                    k = torch.cat([k_tgt, k_cov], dim=1).reshape(b * c, t, -1)
        else:
            k = self.pos_encoding(coords_all)  # (B * C, T, D_k)

        # Compute multi-scale decoder queries in FP32 (+ optional learned frequency tokens).
        # Broadcast across all B * C channels via stride(0) == 0 when target grids match so PreNorm + to_q run once.
        queries: torch.Tensor | None = None
        if not return_latent_only:
            tgt_coords = coords if target_coords is None else target_coords
            shared_tgt = (b == 1) or (tgt_coords.stride(0) == 0)
            if shared_tgt:
                q_single = self.pos_query(tgt_coords[:1])
                if self.pos_query.add_freq_tokens:
                    ft = self.freq_tokens.view(1, 1, len(self.pos_query.scales), -1).to(q_single.dtype)
                    q_single = torch.cat((q_single, ft.expand(1, q_single.shape[1], -1, -1)), dim=-1)
                queries = q_single.expand(b * c, -1, -1, -1)
            else:
                queries = self.pos_query(tgt_coords)
                if self.pos_query.add_freq_tokens:
                    ft = self.freq_tokens.view(1, 1, len(self.pos_query.scales), -1).to(queries.dtype)
                    queries = torch.cat((queries, ft.expand(b, queries.shape[1], -1, -1)), dim=-1)
                if c > 1:
                    queries = repeat(queries, "b t s q -> (b c) t s q", c=c)

        with torch.autocast(device_type=series.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            # 1/4 Geometry encoder (latents attend to timestamp grid) + 2/4 Value encoder (latents read values):
            if use_shared:
                assert k_unique is not None
                u = k_unique.shape[0]
                x_u = self.latents.unsqueeze(0).expand(u, -1, -1)  # (u, M, D)
                x_u = cross_attn_geo(x_u, k=k_unique, v=k_unique, mask=mask_shared) + x_u
                x_u = cross_ff_geo(x_u) + x_u
                if use_rank2_shared:
                    x = val_xattn_rank2_shared(self.lift_values, cross_attn, x_u, k_unique, series_all, mask_shared, b, c)
                else:
                    if u == 1:
                        x = x_u.expand(b, -1, -1)
                    else:
                        x_tgt = x_u[:1].unsqueeze(1).expand(b, 1, -1, -1)
                        x_cov = x_u[1:].unsqueeze(1).expand(b, c - 1, -1, -1)
                        x = torch.cat([x_tgt, x_cov], dim=1).reshape(b * c, self.num_latents, -1)
                    x = cross_attn(x, k=k, v=self.lift_values(series_all), mask=mask) + x
            else:
                # General path for irregular per-sample grids or per-sample NaN/observation masks:
                assert k is not None
                x = repeat(self.latents, "n d -> b n d", b=b * c)  # (B * C, M, D)
                x = cross_attn_geo(x, k=k, v=k, mask=mask) + x
                x = cross_ff_geo(x) + x
                if can_rank2_val:
                    x = val_xattn_rank2_irregular(self.lift_values, cross_attn, x, k, series_all, mask, self.training)
                else:
                    x = cross_attn(x, k=k, v=self.lift_values(series_all), mask=mask) + x

            x = cross_ff(x) + x  # (B * C, M, D)

            # 3/4 Channel-independent latent self-attention -> (B * C, M, D):
            x = self._process_latents_fn(x)
            if return_latent_only:
                return x.view(b, c, self.num_latents, -1).to(series.dtype)

            # 4/4 Multi-scale decoder: query target timestamps against each channel's latents
            # -> (B, C, T_out, S, mlp_feature_dim):
            assert queries is not None
            latents = self.decoder_cross_attn(queries, context=x)

        return latents.view(b, c, latents.shape[1], latents.shape[2], latents.shape[3]).to(series.dtype)
