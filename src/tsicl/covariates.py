"""Per-channel future memory and separate reads from the target latents."""

from __future__ import annotations

import torch
from torch import nn

from .layers import (
    FeedForward,
    MultiheadCrossAttention,
    PreNormCrossBlock,
    across_channels,
)


class MemoryRead(nn.Module):
    """Residual cross-attention with an exact identity for samples without keys."""

    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = MultiheadCrossAttention(d_model, nhead, dropout)

    def forward(self, query, memory, valid=None):
        update = self.attn(self.norm_q(query), self.norm_kv(memory), kv_mask=valid)
        if valid is not None:
            # The attention kernel uses a fallback key for an entirely masked row.
            update = update.masked_fill(~valid.any(dim=1)[:, None, None], 0)
        return query + update


class FutureEncoder(nn.Module):
    """Compress each known trajectory and bind it to its own historical memory."""

    def __init__(self, count: int, d_model: int, nhead: int, d_ff: int, dropout: float):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, count, d_model) * 0.05)
        self.register_buffer("fractions", torch.linspace(0, 1, count).view(1, count, 1), persistent=False)
        self.encode = PreNormCrossBlock(d_model, nhead, d_ff, dropout, use_temporal_bias=True)
        self.read_history = MemoryRead(d_model, nhead, dropout)

    def forward(self, tokens, observed, steps, history):
        # Flatten B,C together until after binding. Channel indices carry no learned identity.
        batch, channels = history.shape[:2]
        start = steps.amin(dim=1, keepdim=True)
        end = steps.amax(dim=1, keepdim=True)
        anchors = start + self.fractions * (end - start)
        future = self.encode(
            self.latents.expand(batch * channels, -1, -1),
            tokens.flatten(0, 1),
            kv_mask=observed.flatten(0, 1),
            q_coords=across_channels(anchors, channels),
            kv_coords=across_channels(steps, channels),
        )
        return self.read_history(future, history.flatten(0, 1)).unflatten(0, (batch, channels))


class TargetBlock(nn.Module):
    """Only the target evolves through depth. Each memory has its own softmax."""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_norm = nn.LayerNorm(d_model)
        self.self_attn = MultiheadCrossAttention(d_model, nhead, dropout)
        self.read_past = MemoryRead(d_model, nhead, dropout)
        self.read_future = MemoryRead(d_model, nhead, dropout)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, target, past=None, past_mask=None, future=None, future_mask=None):
        x = self.self_norm(target)
        target = target + self.self_attn(x, x)
        if past is not None:
            target = self.read_past(target, past, past_mask)
        if future is not None:
            target = self.read_future(target, future, future_mask)
        return target + self.ff(self.norm_ff(target))
