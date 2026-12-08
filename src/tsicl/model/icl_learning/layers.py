# ACKNOWLEDGEMENT:
# Adapted from TabICL (https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_model/layers.py)
# and rotary-embedding-torch (https://github.com/lucidrains/rotary-embedding-torch).

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..encoder.blocks.attention import _sdpa_chunked

SdpaMask = tuple[Tensor, Tensor]
RopeCosSin = tuple[Tensor, Tensor]


def _prepare_sdpa_mask(
    context_mask: Tensor | SdpaMask | None,
    batch_size: int,
    train_size: int,
) -> SdpaMask | None:
    """Convert a `(B, train_size)` boolean mask into `(safe_attn_mask, valid_rows)` for SDPA.

    For rows where every context token is masked out, `safe_attn_mask` falls back to all-`True`
    so `softmax` never produces `NaN`, and `valid_rows` then zeros the attention output.
    Passing an already-prepared tuple avoids recomputing the mask in every Transformer block.
    """
    if context_mask is None:
        return None
    if isinstance(context_mask, tuple):
        return context_mask
    attn_mask = context_mask.bool().view(batch_size, 1, 1, train_size)
    valid_rows = attn_mask.any(dim=-1, keepdim=True)
    return attn_mask | ~valid_rows, valid_rows


def _rotate_half(x: Tensor) -> Tensor:
    """Pairwise 90-degree rotation `(x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)`."""
    x_pairs = x.unflatten(-1, (-1, 2))
    x1, x2 = x_pairs.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_cos_sin(t: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply precomputed `(cos, sin)` rotary factors to `t` `(B, H, L, D)` in `cos.dtype`.

    Angles and `cos`/`sin` are always precomputed in FP32 by `RotaryEmbedding.compute_cos_sin`.
    Passing BF16 `(cos, sin)` during CUDA eval rotates `t` directly in BF16 without FP32 copies,
    while passing FP32 `(cos, sin)` (training / CPU) rotates in FP32 and casts back to `t.dtype`.
    """
    if t.dtype == cos.dtype:
        return (t * cos) + (_rotate_half(t) * sin)
    orig_dtype = t.dtype
    t_rot = t.to(cos.dtype)
    return ((t_rot * cos) + (_rotate_half(t_rot) * sin)).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Continuous-position Rotary Positional Embedding (RoPE) for head dimension `dim`.

    Stores inverse frequencies in `self.freqs` (`shape: (dim // 2,)`) matching the
    `tf_icl.tf_icl.rope.freqs` parameter key in TS-ICL V2 checkpoints.
    """

    def __init__(self, dim: int, theta: float = 10_000.0):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    @torch.autocast("cuda", enabled=False)
    def compute_cos_sin(self, pos: Tensor) -> RopeCosSin:
        """Compute `(cos, sin)` of shape `(1 or B, 1, T, dim)` in FP32 from continuous `pos` `(B, T)` or `(B, T, 1)`."""
        if pos.ndim == 3:
            pos = pos.squeeze(-1)
        # Deduplicate when all batch rows share the same position grid (`stride(0) == 0`):
        if pos.shape[0] > 1 and pos.stride(0) == 0:
            angles = pos[:1].to(self.freqs.dtype).unsqueeze(-1) * self.freqs
            freqs = angles.repeat_interleave(2, dim=-1).unsqueeze(1)  # (1, 1, T, dim)
            return freqs.cos(), freqs.sin()

        angles = pos.to(self.freqs.dtype).unsqueeze(-1) * self.freqs
        freqs = angles.repeat_interleave(2, dim=-1).unsqueeze(1)  # (B, 1, T, dim)
        return freqs.cos(), freqs.sin()


class MultiheadAttention(nn.Module):
    """Split ICL multi-head attention (context self-attention, target cross-attention to context).

    Parameters
    ----------
    embed_dim : int
        Model dimension (total size across all attention heads).
    num_heads : int
        Number of attention heads.
    dropout : float, default=0.0
        Dropout probability applied to attention weights during training.
    bias : bool, default=True
        Whether to include bias parameters on `in_proj` and `out_proj` (`False` in TS-ICL V2).
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        assert embed_dim % num_heads == 0, f"embed_dim {embed_dim} not divisible by num_heads {num_heads}"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        if bias:
            self.in_proj_bias: nn.Parameter | None = nn.Parameter(torch.empty(3 * embed_dim))
        else:
            self.register_parameter("in_proj_bias", None)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        nn.init.xavier_uniform_(self.in_proj_weight)
        if self.in_proj_bias is not None:
            nn.init.zeros_(self.in_proj_bias)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: Tensor,
        train_size: int,
        target_only: bool = False,
        context_mask: Tensor | SdpaMask | None = None,
        rope_cos_sin: RopeCosSin | None = None,
    ) -> Tensor:
        """Compute split ICL multi-head attention with optional continuous RoPE.

        Parameters
        ----------
        x : Tensor of shape (B, seq_len, embed_dim)
            Concatenated context (`[:train_size]`) and target (`[train_size:]`) tokens.
        train_size : int
            Number of leading context tokens. All queries attend exclusively to `[:train_size]`.
        target_only : bool, default=False
            If `True`, compute queries and output only for target tokens (`x[:, train_size:]`),
            still attending to context keys/values (`x[:, :train_size]`).
        context_mask : Tensor or tuple[Tensor, Tensor], optional
            Boolean mask of shape `(B, train_size)` (or precomputed `(sdpa_mask, valid_rows)` pair)
            where `True` marks valid observed context tokens.
        rope_cos_sin : tuple[Tensor, Tensor], optional
            Precomputed `(cos, sin)` tensors of shape `(B, 1, seq_len, head_dim)` for RoPE.

        Returns
        -------
        Tensor
            Shape `(B, seq_len, embed_dim)` or `(B, seq_len - train_size, embed_dim)` when
            `target_only=True`.
        """
        batch_size, _, embed_dim = x.shape

        if target_only:
            # Final block: Q on target tokens [train_size:] only, K/V on context [:train_size].
            w_q, w_kv = self.in_proj_weight.split([embed_dim, 2 * embed_dim], dim=0)
            if self.in_proj_bias is not None:
                b_q, b_kv = self.in_proj_bias.split([embed_dim, 2 * embed_dim], dim=0)
            else:
                b_q = b_kv = None
            q = F.linear(x[:, train_size:], w_q, b_q)
            k_ctx, v_ctx = F.linear(x[:, :train_size], w_kv, b_kv).chunk(2, dim=-1)
        else:
            # Single contiguous QKV GEMM on all tokens; zero-copy slice of K/V to context [:train_size].
            q, k_ctx, v_ctx = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
            k_ctx = k_ctx[:, :train_size]
            v_ctx = v_ctx[:, :train_size]

        q_len = q.shape[1]
        q = q.view(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_ctx = k_ctx.view(batch_size, train_size, self.num_heads, self.head_dim).transpose(1, 2)
        v_ctx = v_ctx.view(batch_size, train_size, self.num_heads, self.head_dim).transpose(1, 2)

        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            if target_only:
                q = apply_rotary_cos_sin(q, cos[:, :, train_size:], sin[:, :, train_size:])
            else:
                q = apply_rotary_cos_sin(q, cos, sin)
            k_ctx = apply_rotary_cos_sin(k_ctx, cos[:, :, :train_size], sin[:, :, :train_size])

        dropout_p = self.dropout if self.training else 0.0
        prepared = _prepare_sdpa_mask(context_mask, batch_size, train_size)
        if prepared is not None:
            sdpa_mask, valid_rows = prepared
            attn = _sdpa_chunked(q, k_ctx, v_ctx, attn_mask=sdpa_mask, dropout_p=dropout_p)
            attn = attn * valid_rows
        else:
            attn = _sdpa_chunked(q, k_ctx, v_ctx, dropout_p=dropout_p)

        attn = attn.transpose(1, 2).contiguous().view(batch_size, q_len, embed_dim)
        return self.out_proj(attn)


class MultiheadAttentionBlock(nn.Module):
    """Pre-LN Transformer block with split ICL attention (context self-attn, target cross-attn).

    Parameters
    ----------
    d_model : int
        Model dimension.
    nhead : int
        Number of attention heads.
    dim_feedforward : int
        Hidden dimension of the feedforward network.
    dropout : float, default=0.0
        Dropout probability.
    activation : str or callable, default="gelu"
        Activation function in the feedforward network (`"relu"`, `"gelu"`, or unary callable).
    bias : bool, default=True
        Whether to include bias parameters in attention projections.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str | Callable[[Tensor], Tensor] = "gelu",
        bias: bool = True,
    ):
        super().__init__()
        self.attn = MultiheadAttention(d_model, nhead, dropout, bias=bias)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        if isinstance(activation, str):
            activations = {"relu": F.relu, "gelu": F.gelu}
            if activation not in activations:
                raise ValueError(f"Unknown activation: {activation}")
            self.activation = activations[activation]
        else:
            self.activation = activation

        self.init_weights()

    def init_weights(self) -> None:
        """Initialize residual output projections to zero for stable training."""
        nn.init.zeros_(self.attn.out_proj.weight)
        if self.attn.out_proj.bias is not None:
            nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.zeros_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    def forward(
        self,
        x: Tensor,
        train_size: int,
        target_only: bool = False,
        context_mask: Tensor | SdpaMask | None = None,
        rope_cos_sin: RopeCosSin | None = None,
    ) -> Tensor:
        """Apply Pre-LN split attention and FFN residual updates."""
        res = x[:, train_size:] if target_only else x
        x = res + self.dropout(
            self.attn(
                self.norm1(x),
                train_size,
                target_only=target_only,
                context_mask=context_mask,
                rope_cos_sin=rope_cos_sin,
            )
        )
        x = x + self.dropout(self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x))))))
        return x


class Encoder(nn.Module):
    """Stack of Pre-LN split ICL Transformer blocks with optional continuous RoPE.

    Parameters
    ----------
    num_blocks : int
        Number of `MultiheadAttentionBlock` layers in the stack.
    d_model : int
        Model dimension.
    nhead : int
        Number of attention heads (must divide `d_model`).
    dim_feedforward : int
        Hidden dimension of the feedforward network in each block.
    dropout : float, default=0.0
        Dropout probability.
    activation : str or callable, default="gelu"
        Activation function in each feedforward block (`"relu"`, `"gelu"`, or unary callable).
    use_rope : bool, default=True
        Whether to apply continuous-position Rotary Positional Embeddings.
    rope_base : float, default=10_000.0
        Base frequency theta for RoPE.
    bias : bool, default=False
        Whether to include bias parameters in attention projections.
    """

    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str | Callable[[Tensor], Tensor] = "gelu",
        use_rope: bool = True,
        rope_base: float = 10_000.0,
        bias: bool = False,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

        self.blocks = nn.ModuleList(
            [
                MultiheadAttentionBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    bias=bias,
                )
                for _ in range(num_blocks)
            ]
        )
        self.use_rope = use_rope
        self.rope: RotaryEmbedding | None = (
            RotaryEmbedding(dim=d_model // nhead, theta=rope_base) if use_rope else None
        )

    def forward(
        self,
        src: Tensor,
        train_size: int,
        target_only: bool = False,
        context_mask: Tensor | None = None,
        pos: Tensor | None = None,
    ) -> Tensor:
        """Process concatenated `(context, target)` tokens through all blocks."""
        out = src
        sdpa_mask = _prepare_sdpa_mask(context_mask, src.shape[0], train_size)
        rope_cos_sin: RopeCosSin | None = None
        if self.rope is not None:
            if pos is None:
                raise ValueError("Encoder with use_rope=True requires continuous positions `pos`.")
            rope_cos_sin = self.rope.compute_cos_sin(pos)

        last_idx = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            out = block(
                x=out,
                train_size=train_size,
                target_only=target_only and i == last_idx,
                context_mask=sdpa_mask,
                rope_cos_sin=rope_cos_sin,
            )
        return out
