from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor, nn

from ..encoder.blocks.attention import CrossAttention, FeedForward
from ..encoder.blocks.utils import PreNorm, PreNormCross
from .layers import Encoder
from .rank2_embed import prepare_rank2_weights, rank2_embed_core

# ACKNOWLEDGEMENT: code adapted from TabICL implementation:
# https://github.com/soda-inria/tabicl/tree/main


class ICLearningCrossAttn(nn.Module):
    """In-context quantile regressor with per-timestep value/covariate cross-attention.

    1. Embeds observed target values (`y_train`) and optional covariates (`y_cov`) into each
       timestep representation `R(t)` via exact rank-2 per-timestep cross-attention with
       `target_token` and fallback `sep_token`s.
    2. Conditions target timesteps on context timesteps via split self-attention (`self.tf_icl`).
    3. Projects target states through a LayerNorm + MLP head to predict `nb_quantiles` quantiles.

    Parameters
    ----------
    d_model : int
        Model dimension.
    num_blocks : int
        Number of attention blocks in the ICL Transformer (`self.tf_icl`).
    nhead : int
        Number of attention heads in `self.tf_icl`.
    dim_feedforward : int
        Hidden dimension of the feedforward network in each `self.tf_icl` block.
    cross_heads : int, default=4
        Number of cross-attention heads used to embed values and covariates.
    cross_dim_head : int, default=64
        Per-head dimension of the value/covariate cross-attention.
    dropout : float, default=0.0
        Dropout probability in `self.tf_icl`.
    activation : str or callable, default="gelu"
        Activation function used in `self.tf_icl` feedforward blocks.
    start_quantile : float, default=0.05
        Lowest predicted quantile level.
    end_quantile : float, default=0.95
        Highest predicted quantile level.
    nb_quantiles : int, default=19
        Number of quantile levels predicted by the output head.
    """

    def __init__(
        self,
        d_model: int,
        num_blocks: int,
        nhead: int,
        dim_feedforward: int,
        cross_heads: int = 4,
        cross_dim_head: int = 64,
        dropout: float = 0.0,
        activation: str | Callable[[Tensor], Tensor] = "gelu",
        start_quantile: float = 0.05,
        end_quantile: float = 0.95,
        nb_quantiles: int = 19,
    ):
        super().__init__()

        self.tf_icl = Encoder(
            num_blocks=num_blocks,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
        )
        self.ln = nn.LayerNorm(d_model)

        # Scalar value and covariate projectors (1 -> d_model):
        self.y_encoder = nn.Linear(1, d_model)
        self.cov_encoder = nn.Linear(1, d_model)

        # Learnable query (`target_token`) and fallback/sink (`sep_token`) tokens:
        self.target_token = nn.Parameter(torch.empty(1, d_model))
        self.sep_token = nn.Parameter(torch.empty(2, d_model))
        nn.init.trunc_normal_(self.target_token, std=0.02)
        nn.init.trunc_normal_(self.sep_token, std=0.02)

        # Per-timestep cross-attention block fusing [y_train, y_cov, sep_token]:
        self.cross_attn = nn.ModuleList([
            PreNormCross(
                d_model,
                CrossAttention(
                    query_dim=d_model,
                    key_dim=d_model,
                    value_dim=d_model,
                    heads=cross_heads,
                    dim_head=cross_dim_head,
                ),
                k_dim=d_model,
                v_dim=d_model,
            ),
            PreNorm(d_model, FeedForward(d_model)),
        ])

        # Quantile prediction head (d_model -> 2 * d_model -> nb_quantiles):
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, nb_quantiles),
        )

        self.start_quantile = start_quantile
        self.end_quantile = end_quantile
        self.nb_quantiles = nb_quantiles
        self.d_model = d_model

        self._bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self._rank2_embed_fn = self._rank2_embed_core

    def _rank2_embed_core(self, *args) -> Tensor:
        """Bound wrapper around `rank2_embed_core` (compiled when `TSICL(compile=True)`)."""
        return rank2_embed_core(self.cross_attn[1], *args)

    def forward(
        self,
        R: Tensor,
        y_train: Tensor,
        y_cov: Tensor | None = None,
        context_mask: Tensor | None = None,
        target_only: bool = True,
    ) -> Tensor:
        """Predict target quantiles conditioned on context observations and optional covariates.

        Parameters
        ----------
        R : Tensor of shape (B, T_ctx + T_q, d_model)
            Per-timestep representations from the encoder, with context first (`[:T_ctx]`)
            and target timesteps after (`[T_ctx:]`).
        y_train : Tensor of shape (B, T_ctx, 1)
            Observed context values (masked entries ignored via `context_mask`).
        y_cov : Tensor of shape (B, C, T_cov, 1), optional
            Optional covariates (`T_cov == T_ctx` or `T_cov == T_ctx + T_q`), may contain `NaN`s.
        context_mask : Tensor of shape (B, T_ctx), optional
            Boolean mask where `True` marks observed context tokens and `False` masks out
            missing/padded context tokens in `self.tf_icl`.
        target_only : bool, default=True
            If `True`, skip computing context outputs in the final Transformer block,
            LayerNorm, and quantile decoder, returning shape `(B, T_q, nb_quantiles)`.

        Returns
        -------
        Tensor
            Predicted quantiles of shape `(B, T_q, nb_quantiles)` (or `(B, T_ctx + T_q, nb_quantiles)`
            when `target_only=False`).
        """
        bs, train_size = y_train.shape[:2]
        target_len = R.shape[1] - train_size
        if y_cov is not None and y_cov.shape[2] not in (train_size, R.shape[1]):
            raise ValueError(
                f"Expected y_cov length {train_size} or {R.shape[1]}, got {y_cov.shape[2]}."
            )

        y_s = y_train.squeeze(-1).float()
        if context_mask is not None:
            context_mask = context_mask.bool().reshape(bs, train_size)
            y_s = torch.where(context_mask, y_s, 0.0)

        is_cuda = R.device.type == "cuda"
        use_bf16 = is_cuda and self._bf16_supported
        out_dtype = y_train.dtype
        cross_attn = cast(PreNormCross[CrossAttention], self.cross_attn[0])
        assert cross_attn.norm_k is not None

        has_cov = y_cov is not None and y_cov.shape[1] > 0
        has_fut_cov = has_cov and y_cov.shape[2] > train_size

        # Stage 1: Inject exact per-timestep values (`y_train`) and covariates (`y_cov`) into `R`.
        # Keep contractions in input precision during training (avoids FP16 gradient underflow);
        # use FP16 during CUDA eval.
        use_fp16 = is_cuda and not self.training
        dtype_m = torch.float16 if use_fp16 else out_dtype
        y_quad, y_ck, z_quad, z_ck, s_sep, m_tr, m_sep, base_bias = prepare_rank2_weights(
            cross_attn,
            self.target_token,
            self.sep_token,
            self.y_encoder,
            self.cov_encoder,
            has_cov,
            has_fut_cov,
            dtype_m,
        )

        z_tr_raw = z_te_raw = None
        if has_cov:
            assert y_cov is not None
            z_raw = y_cov[..., 0].float()
            z_tr_raw = z_raw[:, :, :train_size].permute(0, 2, 1).reshape(bs * train_size, -1)
            if has_fut_cov:
                z_te_raw = z_raw[:, :, train_size:].permute(0, 2, 1).reshape(bs * target_len, -1)

        with torch.autocast(device_type=R.device.type, dtype=torch.float16, enabled=use_fp16):
            R_in = self._rank2_embed_fn(
                R,
                y_s,
                z_tr_raw,
                z_te_raw,
                y_quad,
                y_ck,
                z_quad,
                z_ck,
                s_sep,
                m_tr,
                m_sep,
                base_bias,
                cross_attn.norm_k.eps,
            )

        # Stage 2: Split ICL Transformer (context self-attention + target cross-attention to context):
        with torch.autocast(device_type=R.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            src = self.tf_icl(R_in, train_size=train_size, target_only=target_only, context_mask=context_mask)

        # Stage 3: Final LayerNorm and quantile MLP head in input precision.
        # Enforce non-crossing quantiles at inference via rearrangement (Chernozhukov et al., 2010);
        # keep raw head outputs during training so each head optimizes its own pinball quantile level.
        out = self.decoder(self.ln(src.to(out_dtype)))
        if not self.training:
            out = torch.sort(out, dim=-1).values
        return out
