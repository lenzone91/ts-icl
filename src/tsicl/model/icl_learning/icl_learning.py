from __future__ import annotations

from typing import Callable, cast

import torch
import torch.nn.functional as F
from einops import rearrange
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
       timestep representation `R(t)` via per-timestep cross-attention with `target_token`
       and fallback `sep_token`s.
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
        Dropout probability.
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
        self.target_token = nn.Parameter(torch.randn(1, d_model) * 0.05)
        self.sep_token = nn.Parameter(torch.randn(2, d_model) * 0.05)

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

    def _cross_attend_tokens(
        self,
        q1: Tensor,
        s_sep: Tensor,
        v_sep: Tensor,
        dyn_tokens: Tensor | None,
        dyn_mask: Tensor | None,
        bs: int,
        seq_len: int,
    ) -> Tensor:
        """Dense fallback for per-timestep value/covariate cross-attention when dropout is active."""
        cross_attn = cast(PreNormCross[CrossAttention], self.cross_attn[0])
        cross_ff = self.cross_attn[1]
        assert cross_attn.norm_k is not None and cross_attn.norm_v is not None
        attn = cross_attn.fn
        h = attn.heads
        d_head = attn.to_q.out_features // h
        dropout_p = attn.dropout if self.training else 0.0

        if dyn_tokens is None and dropout_p == 0.0:
            w_sep = s_sep.softmax(dim=1, dtype=torch.float32).to(v_sep.dtype).unsqueeze(-1)
            out = (w_sep * v_sep).sum(dim=1).reshape(1, 1, -1)
            x = attn.resid_drop(attn.to_out(out)) + self.target_token.unsqueeze(0)
            x = cross_ff(x) + x
            return x.expand(bs, seq_len, -1)

        n_tokens = bs * seq_len
        if dyn_tokens is None:
            w = s_sep.expand(n_tokens, -1, -1).softmax(dim=1, dtype=torch.float32).to(v_sep.dtype)
            w = F.dropout(w, p=dropout_p, training=self.training).unsqueeze(-1)
            out = (w * v_sep).sum(dim=1).reshape(n_tokens, 1, -1)
        else:
            k_len = dyn_tokens.shape[1]
            k_dyn = attn.to_k(cross_attn.norm_k(dyn_tokens)).view(n_tokens, k_len, h, d_head)
            v_dyn = attn.to_v(cross_attn.norm_v(dyn_tokens)).view(n_tokens, k_len, h, d_head)
            s_dyn = (k_dyn * q1).sum(dim=-1)  # (N, K, H)
            if dyn_mask is not None:
                s_dyn = s_dyn.masked_fill(~dyn_mask.unsqueeze(-1), float("-inf"))
            scores = torch.cat([s_dyn, s_sep.expand(n_tokens, -1, -1)], dim=1)  # (N, K + 2, H)
            w = scores.softmax(dim=1, dtype=torch.float32).to(v_dyn.dtype)
            if dropout_p > 0.0:
                w = F.dropout(w, p=dropout_p, training=self.training)
            w = w.unsqueeze(-1)
            out = (w[:, :k_len] * v_dyn).sum(dim=1) + (w[:, k_len:] * v_sep).sum(dim=1)
            out = out.reshape(n_tokens, 1, -1)

        x = attn.resid_drop(attn.to_out(out)) + self.target_token.unsqueeze(0)
        x = cross_ff(x) + x
        return x.view(bs, seq_len, -1)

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
        train_size = y_train.shape[1]
        target_len = R.shape[1] - train_size
        bs = len(y_train)
        if y_cov is not None:
            assert (y_cov.shape[2] == train_size) or (y_cov.shape[2] == R.shape[1])

        if context_mask is not None:
            context_mask = context_mask.bool().reshape(bs, train_size)
            y_train = torch.where(context_mask.unsqueeze(-1), y_train, torch.zeros_like(y_train))

        is_cuda = R.device.type == "cuda"
        use_bf16 = is_cuda and self._bf16_supported
        out_dtype = y_train.dtype

        cross_attn = cast(PreNormCross[CrossAttention], self.cross_attn[0])
        assert cross_attn.norm_k is not None and cross_attn.norm_v is not None
        attn = cross_attn.fn
        h = attn.heads
        d_head = attn.to_q.out_features // h
        use_rank2 = (
            (not self.training or attn.dropout == 0.0)
            and cross_attn.norm_k.eps == cross_attn.norm_v.eps
        )

        # Stage 1: Inject exact per-timestep values (`y_train`) and covariates (`y_cov`) into `R`.
        # Keep contractions in input precision during training (avoids FP16 gradient underflow);
        # use FP16 during CUDA eval.
        use_fp16 = is_cuda and not self.training
        with torch.autocast(device_type=R.device.type, dtype=torch.float16, enabled=use_fp16):
            if use_rank2:
                has_cov = y_cov is not None and y_cov.shape[1] > 0
                has_fut_cov = has_cov and y_cov.shape[-2] > train_size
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

                y_s = y_train.squeeze(-1).float()
                z_tr_raw = z_te_raw = None
                if has_cov:
                    assert y_cov is not None
                    z_raw = y_cov[..., 0].float()
                    z_tr_raw = z_raw[:, :, :train_size].permute(0, 2, 1).reshape(bs * train_size, -1)
                    if has_fut_cov:
                        z_te_raw = z_raw[:, :, train_size:].permute(0, 2, 1).reshape(bs * target_len, -1)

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
            else:
                # Fallback path when CrossAttention dropout is active during training:
                q1 = attn.to_q(cross_attn.norm(self.target_token.unsqueeze(0))).view(1, 1, h, d_head) * (d_head ** -0.5)
                sep = self.sep_token.unsqueeze(0)
                k_sep = attn.to_k(cross_attn.norm_k(sep)).view(1, 2, h, d_head)
                v_sep = attn.to_v(cross_attn.norm_v(sep)).view(1, 2, h, d_head)
                s_sep = (k_sep * q1).sum(dim=-1)  # (1, 2, H)

                y = self.y_encoder(y_train.float())
                train_dyn: list[Tensor] = [y.reshape(bs * train_size, 1, -1)]
                train_mask: Tensor | None = None
                test_dyn: Tensor | None = None
                test_mask: Tensor | None = None

                if y_cov is not None:
                    is_observed = ~torch.isnan(y_cov)
                    z = self.cov_encoder(torch.nan_to_num(y_cov, nan=0.0))
                    train_dyn.append(
                        rearrange(z[:, :, :train_size, :], "b c t d -> (b t) c d", b=bs, t=train_size)
                    )
                    train_mask = torch.cat(
                        [
                            torch.ones(bs * train_size, 1, device=z.device, dtype=torch.bool),
                            rearrange(is_observed[..., :train_size, 0], "b c t -> (b t) c"),
                        ],
                        dim=1,
                    )
                    if z.shape[-2] > train_size:
                        test_dyn = rearrange(z[:, :, train_size:, :], "b c t d -> (b t) c d", b=bs, t=target_len)
                        test_mask = rearrange(is_observed[..., train_size:, 0], "b c t -> (b t) c")

                train_dyn_cat = train_dyn[0] if len(train_dyn) == 1 else torch.cat(train_dyn, dim=1)
                x_tr = self._cross_attend_tokens(q1, s_sep, v_sep, train_dyn_cat, train_mask, bs, train_size)
                x_te = self._cross_attend_tokens(q1, s_sep, v_sep, test_dyn, test_mask, bs, target_len)
                R_in = R + torch.cat([x_tr, x_te], dim=1).to(R.dtype)

        # Stage 2: Split ICL Transformer (context self-attention + target cross-attention to context):
        with torch.autocast(device_type=R.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            src = self.tf_icl(R_in, train_size=train_size, target_only=target_only, context_mask=context_mask)

        # Stage 3: Final LayerNorm and quantile MLP head in FP32:
        return self.decoder(self.ln(src.to(out_dtype)))
