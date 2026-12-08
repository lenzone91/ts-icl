from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..encoder.blocks.attention import CrossAttention, FeedForward, _sdpa_chunked
from ..encoder.blocks.utils import PreNorm, PreNormCross
from .layers import Encoder, RopeCosSin, SdpaMask, _prepare_sdpa_mask
from .rank2_embed import (
    prepare_rank2_unified_weights,
    rank2_fuse_scalars,
    rank2_unknown_target,
)

# ACKNOWLEDGEMENT: code adapted from TabICL implementation:
# https://github.com/soda-inria/tabicl/tree/main


class VariableAttention(nn.Module):
    """Self-attention across the `K` variables of every timestep `(N, K, D)` with `N = B * T`.

    Uses `_sdpa_chunked` to split `N` above CUDA's attention grid cap (`32 768`), and
    supports `target_only=True` on the final block to compute queries and output projection
    solely for the target variable row `0`.
    """

    def __init__(self, d_model: int, nhead: int, bias: bool = False):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: Tensor, target_only: bool = False) -> Tensor:
        """Apply inter-variate attention over `(N, K, D)` -> `(N, K, D)` (or `(N, 1, D)` if `target_only`)."""
        n, k_len, d = x.shape
        if target_only:
            w_q, w_kv = self.in_proj.weight.split([d, 2 * d], dim=0)
            if self.in_proj.bias is not None:
                b_q, b_kv = self.in_proj.bias.split([d, 2 * d], dim=0)
            else:
                b_q = b_kv = None
            q = F.linear(x[:, :1], w_q, b_q).view(n, 1, self.nhead, self.head_dim).transpose(1, 2)
            k, v = F.linear(x, w_kv, b_kv).view(n, k_len, 2, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
            out = _sdpa_chunked(q, k, v)
            return self.out_proj(out.transpose(1, 2).reshape(n, 1, d))

        q, k, v = self.in_proj(x).view(n, k_len, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        out = _sdpa_chunked(q, k, v)
        return self.out_proj(out.transpose(1, 2).reshape(n, k_len, d))


class ICLearningCrossAttn(nn.Module):
    """TS-ICL V2 2D factorized in-context quantile regressor (`cov_mode="rows"`, `value_mode="unified"`).

    1. Embeds observed target (`y_train`) and covariate (`y_cov`) scalar values uniformly via
       exact rank-2 cross-attention (`y_encoder` + `target_token` + `sep_token`), filling
       unobserved target positions with the unknown-target token and unobserved covariates
       with `cov_missing`, then adds per-role embeddings `role_emb` (`0 = target, 1 = covariate`).
    2. Runs `num_blocks` factorized 2D Transformer blocks alternating inter-variate attention
       (`var_norm` + `var_attn` across `K = 1 + C` rows at each timestep) and split temporal
       ICL attention (`tf_icl.blocks` with continuous RoPE along each row).
    3. Projects target row 0 horizon states through `LayerNorm + MLP` to predict `nb_quantiles`.

    Parameters
    ----------
    d_model : int
        Model dimension.
    num_blocks : int
        Number of factorized 2D ICL blocks.
    nhead : int
        Number of attention heads in temporal ICL attention (`self.tf_icl`).
    dim_feedforward : int
        Hidden dimension of the feedforward network in each temporal block.
    cross_heads : int, default=4
        Number of cross-attention heads used to embed scalar values.
    cross_dim_head : int, default=64
        Per-head dimension of scalar value cross-attention.
    dropout : float, default=0.0
        Dropout probability in `self.tf_icl`.
    activation : str or callable, default="gelu"
        Activation function used in `self.tf_icl` feedforward blocks.
    use_rope : bool, default=True
        Whether to use continuous-position RoPE in temporal attention.
    rope_base : float, default=10_000.0
        Base frequency theta for RoPE.
    attn_bias : bool, default=False
        Whether to include bias parameters in attention projections (`False` in TS-ICL V2).
    var_nhead : int, default=4
        Number of attention heads in `VariableAttention`.
    start_quantile : float, default=0.01
        Lowest predicted quantile level.
    end_quantile : float, default=0.99
        Highest predicted quantile level.
    nb_quantiles : int, default=99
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
        use_rope: bool = True,
        rope_base: float = 10_000.0,
        attn_bias: bool = False,
        var_nhead: int = 4,
        start_quantile: float = 0.01,
        end_quantile: float = 0.99,
        nb_quantiles: int = 99,
    ):
        super().__init__()

        self.use_rope = use_rope
        self.tf_icl = Encoder(
            num_blocks=num_blocks,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            use_rope=use_rope,
            rope_base=rope_base,
            bias=attn_bias,
        )
        self.ln = nn.LayerNorm(d_model)

        # Unified scalar value projector (shared by target and covariates):
        self.y_encoder = nn.Linear(1, d_model)

        # Row-mode parameters: role embedding (0 = target, 1 = covariate), missing covariate token,
        # and per-block inter-variate Pre-LN self-attention:
        self.role_emb = nn.Parameter(torch.zeros(2, d_model))
        self.cov_missing = nn.Parameter(torch.randn(d_model) * 0.05)
        self.var_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_blocks)])
        self.var_attn = nn.ModuleList([VariableAttention(d_model, var_nhead, bias=attn_bias) for _ in range(num_blocks)])

        # Learnable query (`target_token`) and fallback/sink (`sep_token`) tokens for scalar fusion:
        self.target_token = nn.Parameter(torch.empty(1, d_model))
        self.sep_token = nn.Parameter(torch.empty(2, d_model))
        nn.init.trunc_normal_(self.target_token, std=0.02)
        nn.init.trunc_normal_(self.sep_token, std=0.02)

        # Scalar value cross-attention block fusing `[y_encoder(s), sep_token]`:
        self.cross_attn = nn.ModuleList([
            PreNormCross(
                d_model,
                CrossAttention(
                    query_dim=d_model,
                    key_dim=d_model,
                    value_dim=d_model,
                    heads=cross_heads,
                    dim_head=cross_dim_head,
                    out_bias=attn_bias,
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
        self._rank2_fuse_fn = self._rank2_fuse_core

    def _rank2_fuse_core(self, *args) -> Tensor:
        """Bound wrapper around `rank2_fuse_scalars` (compiled when `TSICL(compile=True)`)."""
        return rank2_fuse_scalars(self.cross_attn[1], *args)

    def _embed_unified_rows(
        self,
        R: Tensor,
        y_train: Tensor,
        y_cov: Tensor | None,
        context_mask: Tensor | None,
        use_fp16: bool,
    ) -> Tensor:
        """Add unified scalar value embeddings + role embeddings to `(B, K, T, D)` encoder features."""
        bs, k_rows, seq_len, d = R.shape
        train_size = y_train.shape[1]
        out_dtype = R.dtype

        cross_attn = cast(PreNormCross[CrossAttention], self.cross_attn[0])
        assert cross_attn.norm_k is not None
        dtype_m = torch.float16 if use_fp16 else out_dtype
        y_quad, y_ck, s_sep, m_obs, m_sep, base_bias = prepare_rank2_unified_weights(
            cross_attn,
            self.target_token,
            self.sep_token,
            self.y_encoder,
            dtype_m,
        )

        with torch.autocast(device_type=R.device.type, dtype=torch.float16, enabled=use_fp16):
            unknown_tgt = rank2_unknown_target(self.cross_attn[1], s_sep, m_sep, base_bias).to(out_dtype)

            # Fast path: univariate with complete context (no covariates, no missing context values):
            if k_rows == 1 and context_mask is None:
                y_emb = self._rank2_fuse_fn(
                    y_train.reshape(-1), y_quad, y_ck, s_sep, m_obs, base_bias, cross_attn.norm_k.eps
                ).view(bs, 1, train_size, d).to(out_dtype)
                role0 = self.role_emb[0].to(out_dtype)
                ctx_part = R[:, :, :train_size] + y_emb + role0
                if seq_len == train_size:
                    return ctx_part
                tgt_part = R[:, :, train_size:] + (unknown_tgt + role0)
                return torch.cat([ctx_part, tgt_part], dim=2)

            # General 2D table path `(B, K, T)` with covariates and/or missing target context:
            target_vals = y_train.to(out_dtype)
            if context_mask is not None:
                target_vals = target_vals.masked_fill(~context_mask.unsqueeze(-1), float("nan"))
            horizon_nan = torch.full(
                (bs, 1, seq_len - train_size, 1), float("nan"), dtype=out_dtype, device=R.device
            )
            val_rows = [torch.cat([target_vals[:, None], horizon_nan], dim=2)]

            if k_rows > 1:
                assert y_cov is not None
                cov_vals = y_cov.to(out_dtype)
                if cov_vals.shape[2] < seq_len:
                    cov_nan = torch.full(
                        (bs, cov_vals.shape[1], seq_len - cov_vals.shape[2], 1),
                        float("nan"),
                        dtype=out_dtype,
                        device=R.device,
                    )
                    cov_vals = torch.cat([cov_vals, cov_nan], dim=2)
                val_rows.append(cov_vals)

            v_table = torch.cat(val_rows, dim=1)[..., 0]  # (B, K, T)
            observed = torch.isfinite(v_table)

            tok = R.new_empty(bs, k_rows, seq_len, d)
            if observed.any():
                tok[observed] = self._rank2_fuse_fn(
                    v_table[observed], y_quad, y_ck, s_sep, m_obs, base_bias, cross_attn.norm_k.eps
                ).to(out_dtype)

            # Fill unobserved positions: unknown target token on row 0, cov_missing on rows 1..K-1.
            cov_miss = self.cov_missing.to(out_dtype)
            unk_row0 = unknown_tgt.view(1, 1, 1, d)
            tok[:, :1] = torch.where(observed[:, :1].unsqueeze(-1), tok[:, :1], unk_row0)
            if k_rows > 1:
                tok[:, 1:] = torch.where(observed[:, 1:].unsqueeze(-1), tok[:, 1:], cov_miss.view(1, 1, 1, d))

        role_idx = torch.ones(k_rows, dtype=torch.long, device=R.device)
        role_idx[0] = 0
        role = self.role_emb.to(out_dtype)[role_idx].view(1, k_rows, 1, d)
        return R + tok + role

    def forward(
        self,
        R: Tensor,
        y_train: Tensor,
        y_cov: Tensor | None = None,
        context_mask: Tensor | None = None,
        pos: Tensor | None = None,
        target_only: bool = True,
    ) -> Tensor:
        """Predict target quantiles conditioned on context observations and optional covariates.

        Parameters
        ----------
        R : Tensor of shape `(B, T, d_model)` or `(B, 1 + C, T, d_model)`
            Per-timestep localized representations from `PerceiverEncoder` + `to_tf_icl`,
            with context first (`[:T_ctx]`) and query/horizon timesteps after (`[T_ctx:]`).
        y_train : Tensor of shape `(B, T_ctx, 1)`
            Observed context values (missing entries masked via `context_mask`).
        y_cov : Tensor of shape `(B, C, T_cov, 1)`, optional
            Optional covariates (`T_cov == T_ctx` or `T_cov == T`), may contain `NaN`s.
        context_mask : Tensor of shape `(B, T_ctx)`, optional
            Boolean mask where `True` marks observed context target points and `False` masks out
            missing/padded target positions end-to-end.
        pos : Tensor of shape `(B, T)` or `(B, T, 1)`, optional
            Continuous RoPE positions (`target_coords * grid_len`), required when `use_rope=True`.
        target_only : bool, default=True
            If `True`, compute the final temporal block, LayerNorm, and quantile decoder only on
            row 0's query tokens `[T_ctx:]`, returning `(B, T_q, nb_quantiles)`.

        Returns
        -------
        Tensor
            Predicted quantiles of shape `(B, T_q, nb_quantiles)` (or `(B, T, nb_quantiles)`
            when `target_only=False`).
        """
        if R.ndim == 3:
            R = R.unsqueeze(1)
            y_cov = None
        bs, k_rows, seq_len, d = R.shape
        train_size = y_train.shape[1]

        if y_cov is not None and y_cov.shape[2] not in (train_size, seq_len):
            raise ValueError(
                f"Expected y_cov length {train_size} or {seq_len}, got {y_cov.shape[2]}."
            )
        if context_mask is not None:
            context_mask = context_mask.bool().reshape(bs, train_size)

        is_cuda = R.device.type == "cuda"
        use_bf16 = is_cuda and self._bf16_supported
        use_fp16 = is_cuda and not self.training
        out_dtype = y_train.dtype

        # Stage 1: Exact rank-2 unified scalar value + role embedding -> (B, K, T, D):
        X = self._embed_unified_rows(R, y_train, y_cov, context_mask, use_fp16=use_fp16)

        # Precompute RoPE (cos, sin) once in FP32 for exact long-horizon phase, then cast once to BF16
        # during CUDA eval so the 24 rotations across 12 blocks avoid FP32 copies (FP32 kept in training).
        rope_cos_sin_tgt: RopeCosSin | None = None
        rope_cos_sin_all: RopeCosSin | None = None
        if self.tf_icl.rope is not None:
            if pos is None:
                raise ValueError("ICLearningCrossAttn with use_rope=True requires continuous `pos`.")
            cos_b, sin_b = self.tf_icl.rope.compute_cos_sin(pos)  # (1 or B, 1, T, head_dim), FP32
            if use_bf16 and not self.training:
                cos_b = cos_b.to(torch.bfloat16)
                sin_b = sin_b.to(torch.bfloat16)
            rope_cos_sin_tgt = (cos_b, sin_b)
            if k_rows == 1 or cos_b.shape[0] == 1:
                rope_cos_sin_all = rope_cos_sin_tgt
            else:
                rope_cos_sin_all = (
                    cos_b.repeat_interleave(k_rows, dim=0),
                    sin_b.repeat_interleave(k_rows, dim=0),
                )

        # Prepare SDPA context masks once: row 0 masks missing target steps, covariate rows attend freely.
        sdpa_mask_tgt: SdpaMask | None = _prepare_sdpa_mask(context_mask, bs, train_size)
        sdpa_mask_all: SdpaMask | None = sdpa_mask_tgt
        if context_mask is not None and k_rows > 1:
            row_masks = torch.ones(bs, k_rows, train_size, dtype=torch.bool, device=R.device)
            row_masks[:, 0] = context_mask
            sdpa_mask_all = _prepare_sdpa_mask(row_masks.reshape(bs * k_rows, train_size), bs * k_rows, train_size)

        # Stage 2: 2D factorized ICL Transformer (inter-variate attention + temporal split ICL attention):
        last_idx = len(self.tf_icl.blocks) - 1
        with torch.autocast(device_type=R.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            for i, (block, ln, va) in enumerate(zip(self.tf_icl.blocks, self.var_norm, self.var_attn)):
                is_last = i == last_idx
                if is_last:
                    # On the final block, only target row 0 is decoded:
                    if k_rows > 1:
                        z = X.permute(0, 2, 1, 3).reshape(bs * seq_len, k_rows, d)
                        x_tgt = z[:, :1] + va(ln(z), target_only=True)
                        x_tgt = x_tgt.view(bs, seq_len, d)
                    else:
                        x_tgt = X[:, 0]
                    src = block(
                        x=x_tgt,
                        train_size=train_size,
                        target_only=target_only,
                        context_mask=sdpa_mask_tgt,
                        rope_cos_sin=rope_cos_sin_tgt,
                    )
                else:
                    if k_rows > 1:
                        z = X.permute(0, 2, 1, 3).reshape(bs * seq_len, k_rows, d)
                        z = z + va(ln(z))
                        X = z.view(bs, seq_len, k_rows, d).permute(0, 2, 1, 3)
                    X = block(
                        x=X.reshape(bs * k_rows, seq_len, d),
                        train_size=train_size,
                        target_only=False,
                        context_mask=sdpa_mask_all,
                        rope_cos_sin=rope_cos_sin_all,
                    ).view(bs, k_rows, seq_len, d)

        # Stage 3: Final LayerNorm and quantile MLP head in input precision (FP32):
        return self.decoder(self.ln(src.to(out_dtype)))
