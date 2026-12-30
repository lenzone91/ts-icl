"""Patched Time + Group Attention backbone (Chronos-2/3-Mini style) and covariate branch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .layers import FeedForward, RMSNorm, safe_key_mask


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to `(..., L, head_dim)`."""
    x_f = x.float()
    x1, x2 = x_f[..., 0::2], x_f[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).to(x.dtype)


class _PatchResidualIn(nn.Module):
    """Chronos-style residual MLP projecting a flattened patch into `d_model`."""

    def __init__(self, in_dim: int, d_model: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.skip = nn.Linear(in_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x))) + self.skip(x)


class _TimeSelfAttention(nn.Module):
    """Multi-head self-attention along the patch-time axis with RoPE."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (N, L, D), key_mask: (N, L) bool
        n, length, d = x.shape
        qkv = self.qkv(x).view(n, length, 3, self.nhead, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (N, H, L, hd)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn_mask = None if key_mask is None else safe_key_mask(key_mask)[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(out.transpose(1, 2).reshape(n, length, d))


class _GroupSelfAttention(nn.Module):
    """Permutation-invariant multi-head self-attention across channels at each patch."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        # x: (N, K, D), key_mask: (N, K) bool
        n, k, d = x.shape
        qkv = self.qkv(x).view(n, k, 3, self.nhead, self.head_dim)
        q, k_t, v = qkv.permute(2, 0, 3, 1, 4)  # each (N, H, K, hd)
        attn_mask = safe_key_mask(key_mask)[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q,
            k_t,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(out.transpose(1, 2).reshape(n, k, d))


class _TimeGroupBlock(nn.Module):
    """Chronos-2/3 encoder block: TimeSelfAttention -> GroupSelfAttention -> FFN."""

    def __init__(
        self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.time_norm = RMSNorm(d_model)
        self.time_attn = _TimeSelfAttention(d_model, nhead, dropout=dropout)
        self.group_norm = RMSNorm(d_model)
        self.group_attn = _GroupSelfAttention(d_model, nhead, dropout=dropout)
        self.ff_norm = RMSNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        patch_valid: torch.Tensor,
    ) -> torch.Tensor:
        # h: (B, K, L, D), patch_valid: (B, K, L) bool
        b, k, length, d = h.shape

        # 1. Time self-attention (independently per channel)
        ht = self.time_norm(h.reshape(b * k, length, d))
        ht = self.time_attn(ht, cos, sin, key_mask=patch_valid.reshape(b * k, length))
        h = h + ht.view(b, k, length, d)

        # 2. Group self-attention (independently per patch across K channels)
        if k > 1:
            hg = h.transpose(1, 2).reshape(b * length, k, d)
            gmask = patch_valid.transpose(1, 2).reshape(b * length, k)
            hg = self.group_attn(self.group_norm(hg), gmask)
            h = h + hg.view(b, length, k, d).transpose(1, 2)

        # 3. FeedForward
        h = h + self.ff(self.ff_norm(h))
        return h


class PatchedTimeGroupBackbone(nn.Module):
    """Chronos-2/3-Mini style patched Time+Group Attention encoder -> `(B, H, out_dim)`.

    Can be used either as a standalone ~28M-param backbone (`Chronos3Mini`) or as a
    compact zero-initialized multivariate/covariate branch (`N28PatchCov`).
    """

    def __init__(
        self,
        *,
        d_model: int = 512,
        nhead: int = 8,
        d_ff: int = 1536,
        num_layers: int = 6,
        patch_size: int = 16,
        d_sub: int = 128,
        out_dim: int = 512,
        dropout: float = 0.0,
        zero_init_out: bool = False,
        checkpoint_threshold: int = 4096,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.patch_size = patch_size
        self.d_sub = d_sub
        self.checkpoint_threshold = checkpoint_threshold

        self.patch_in = _PatchResidualIn(3 * patch_size, d_model)
        self.reg_token = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)
        self.role_emb = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.seg_emb = nn.Parameter(torch.randn(2, d_model) * 0.02)

        self.blocks = nn.ModuleList(
            _TimeGroupBlock(d_model, nhead, d_ff, dropout=dropout)
            for _ in range(num_layers)
        )
        self.final_norm = RMSNorm(d_model)
        self.unpatch_fc1 = nn.Linear(d_model, patch_size * d_sub)
        self.unpatch_fc2 = nn.Linear(d_sub, out_dim, bias=not zero_init_out)
        if zero_init_out:
            nn.init.zeros_(self.unpatch_fc2.weight)

        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_cache(
        self, length: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(length, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))
        return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

    def forward(
        self,
        x: torch.Tensor,
        observed: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
    ) -> torch.Tensor:
        """Encode `(B, K, T or T+H, 1)` into horizon features `(B, H, out_dim)`."""
        b, k, total, _ = x.shape
        length = context.size(1)
        horizon = queries.size(1)
        p = self.patch_size
        dtype = self.patch_in.fc1.weight.dtype
        device = x.device

        t_last = context[:, -1:, 0].float()  # (B, 1)

        # --- Context patches (left-padded so the last context step ends the final context patch) ---
        n_ctx = (length + p - 1) // p
        pad_ctx = n_ctx * p - length

        val_ctx = x[:, :, :length, 0].float()
        obs_ctx = observed[:, :, :length]
        rel_ctx = ((context[:, :, 0].float() - t_last) / 2048.0).clamp(-4.0, 4.0)
        if pad_ctx > 0:
            val_ctx = F.pad(val_ctx, (pad_ctx, 0), value=0.0)
            obs_ctx = F.pad(obs_ctx, (pad_ctx, 0), value=False)
            rel_ctx = F.pad(rel_ctx, (pad_ctx, 0), value=0.0)
        val_ctx = val_ctx.masked_fill(~obs_ctx, 0.0)

        val_ctx = val_ctx.view(b, k, n_ctx, p)
        obs_ctx_p = obs_ctx.view(b, k, n_ctx, p)
        rel_ctx_p = rel_ctx.view(b, 1, n_ctx, p).expand(b, k, n_ctx, p)
        ctx_feats = torch.cat((val_ctx, obs_ctx_p.float(), rel_ctx_p), dim=-1).to(dtype)

        # --- Future patches (right-padded; target channel k=0 is NEVER observed in the future) ---
        n_fut = (horizon + p - 1) // p
        pad_fut = n_fut * p - horizon

        if total > length:
            val_fut = x[:, :, length : length + horizon, 0].float()
            obs_fut = observed[:, :, length : length + horizon].clone()
            obs_fut[:, 0, :] = False
        else:
            val_fut = torch.zeros((b, k, horizon), device=device, dtype=torch.float32)
            obs_fut = torch.zeros((b, k, horizon), device=device, dtype=torch.bool)
        rel_fut = ((queries[:, :, 0].float() - t_last) / 2048.0).clamp(-4.0, 4.0)
        if pad_fut > 0:
            val_fut = F.pad(val_fut, (0, pad_fut), value=0.0)
            obs_fut = F.pad(obs_fut, (0, pad_fut), value=False)
            rel_fut = F.pad(rel_fut, (0, pad_fut), value=0.0)
        val_fut = val_fut.masked_fill(~obs_fut, 0.0)

        val_fut = val_fut.view(b, k, n_fut, p)
        obs_fut_p = obs_fut.view(b, k, n_fut, p)
        rel_fut_p = rel_fut.view(b, 1, n_fut, p).expand(b, k, n_fut, p)
        fut_feats = torch.cat((val_fut, obs_fut_p.float(), rel_fut_p), dim=-1).to(dtype)

        # --- Embed patches + REG token + segment/role embeddings ---
        seg = self.seg_emb.to(dtype)
        ctx_emb = self.patch_in(ctx_feats) + seg[0]
        fut_emb = self.patch_in(fut_feats) + seg[1]
        reg = self.reg_token.to(dtype).expand(b, k, 1, -1)
        h = torch.cat((ctx_emb, reg, fut_emb), dim=2)  # (B, K, L, D)

        role = self.role_emb.to(dtype)
        if k == 1:
            h = h + role[:1][None, :, None, :]
        else:
            role_k = torch.cat((role[:1], role[1:].expand(k - 1, -1)), dim=0)
            h = h + role_k[None, :, None, :]

        # --- Per-patch validity mask: target k=0 always valid; covariates valid where observed ---
        ctx_valid = obs_ctx_p.any(dim=-1)  # (B, K, n_ctx)
        fut_valid = obs_fut_p.any(dim=-1)  # (B, K, n_fut)
        reg_valid = observed.any(dim=-1, keepdim=True)  # (B, K, 1)
        patch_valid = torch.cat((ctx_valid, reg_valid, fut_valid), dim=2)  # (B, K, L)
        patch_valid = patch_valid.clone()
        patch_valid[:, 0, :] = True

        # --- Transformer blocks ---
        seq_len = h.size(2)
        cos, sin = self._rope_cache(seq_len, device)
        use_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and b * k * seq_len >= self.checkpoint_threshold
        )
        for block in self.blocks:
            if use_ckpt:
                h = checkpoint(block, h, cos, sin, patch_valid, use_reentrant=False)
            else:
                h = block(h, cos, sin, patch_valid)

        # --- Unpatch target future tokens -> (B, H, out_dim) ---
        target_fut = self.final_norm(h[:, 0, n_ctx + 1 :, :])  # (B, n_fut, D)
        sub = F.gelu(self.unpatch_fc1(target_fut)).view(b, n_fut * p, self.d_sub)
        return self.unpatch_fc2(sub[:, :horizon, :])


class _GroupFFBlock(nn.Module):
    """Per-patch cross-channel attention + FFN (leaves temporal mixing to Gabor)."""

    def __init__(
        self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.group_norm = RMSNorm(d_model)
        self.group_attn = _GroupSelfAttention(d_model, nhead, dropout=dropout)
        self.ff_norm = RMSNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout=dropout)

    def forward(self, h: torch.Tensor, patch_valid: torch.Tensor) -> torch.Tensor:
        # h: (B, K, L, D), patch_valid: (B, K, L) bool
        b, k, length, d = h.shape
        if k > 1:
            hg = h.transpose(1, 2).reshape(b * length, k, d)
            gmask = patch_valid.transpose(1, 2).reshape(b * length, k)
            hg = self.group_attn(self.group_norm(hg), gmask)
            h = h + hg.view(b, length, k, d).transpose(1, 2)
        h = h + self.ff(self.ff_norm(h))
        return h


class PatchGroupEncoder(nn.Module):
    """Patch `(y, cov_1..C)` at stride `P=8`, mix channels via GroupSelfAttention,
    and output vector patch tokens `(B, 1, L_ctx+L_fut, d_tok)` for Gabor + future skip."""

    def __init__(
        self,
        *,
        patch_size: int = 8,
        d_patch: int = 256,
        nhead: int = 4,
        d_ff: int = 768,
        num_layers: int = 2,
        d_tok: int = 64,
        d_model: int = 512,
        d_sub: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.d_sub = d_sub
        self.patch_in = _PatchResidualIn(3 * patch_size, d_patch)
        self.role_emb = nn.Parameter(torch.randn(2, d_patch) * 0.02)
        self.seg_emb = nn.Parameter(torch.randn(2, d_patch) * 0.02)
        self.blocks = nn.ModuleList(
            _GroupFFBlock(d_patch, nhead, d_ff, dropout=dropout)
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(d_patch)
        self.to_gabor = nn.Linear(d_patch, d_tok)
        self.fut_skip = nn.Linear(d_patch, d_model, bias=False)
        self.unpatch_fc1 = nn.Linear(d_model, patch_size * d_sub)
        self.unpatch_fc2 = nn.Linear(d_sub, d_model)

    def encode(
        self,
        x: torch.Tensor,
        observed: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(gabor_vals, gabor_mask, ctx_coords_p, fut_coords_p, fut_skip)`."""
        b, k, total, _ = x.shape
        length = context.size(1)
        horizon = queries.size(1)
        p = self.patch_size
        dtype = self.patch_in.fc1.weight.dtype
        device = x.device

        t_last = context[:, -1:, 0].float()

        # Context patches (left-padded)
        n_ctx = (length + p - 1) // p
        pad_ctx = n_ctx * p - length
        val_ctx = x[:, :, :length, 0].float()
        obs_ctx = observed[:, :, :length]
        c_coords = context[:, :, 0].float()
        c_real = torch.ones((b, length), device=device, dtype=torch.bool)
        if pad_ctx > 0:
            val_ctx = F.pad(val_ctx, (pad_ctx, 0), value=0.0)
            obs_ctx = F.pad(obs_ctx, (pad_ctx, 0), value=False)
            c_coords = F.pad(c_coords, (pad_ctx, 0), value=0.0)
            c_real = F.pad(c_real, (pad_ctx, 0), value=False)
        val_ctx = val_ctx.masked_fill(~obs_ctx, 0.0)
        rel_ctx = (((c_coords - t_last) / 2048.0).clamp(-4.0, 4.0)).masked_fill(~c_real, 0.0)

        c_coords_p = c_coords.view(b, n_ctx, p)
        c_real_p = c_real.view(b, n_ctx, p).float()
        ctx_coords_p = (
            (c_coords_p * c_real_p).sum(dim=-1) / c_real_p.sum(dim=-1).clamp_min(1.0)
        ).unsqueeze(-1)  # (B, n_ctx, 1)

        val_ctx_p = val_ctx.view(b, k, n_ctx, p)
        obs_ctx_p = obs_ctx.view(b, k, n_ctx, p)
        rel_ctx_p = rel_ctx.view(b, 1, n_ctx, p).expand(b, k, n_ctx, p)
        ctx_feats = torch.cat((val_ctx_p, obs_ctx_p.float(), rel_ctx_p), dim=-1).to(dtype)

        # Future patches (right-padded; target k=0 always masked out)
        n_fut = (horizon + p - 1) // p
        pad_fut = n_fut * p - horizon
        if total > length:
            val_fut = x[:, :, length : length + horizon, 0].float()
            obs_fut = observed[:, :, length : length + horizon].clone()
            obs_fut[:, 0, :] = False
        else:
            val_fut = torch.zeros((b, k, horizon), device=device, dtype=torch.float32)
            obs_fut = torch.zeros((b, k, horizon), device=device, dtype=torch.bool)
        f_coords = queries[:, :, 0].float()
        f_real = torch.ones((b, horizon), device=device, dtype=torch.bool)
        if pad_fut > 0:
            val_fut = F.pad(val_fut, (0, pad_fut), value=0.0)
            obs_fut = F.pad(obs_fut, (0, pad_fut), value=False)
            f_coords = F.pad(f_coords, (0, pad_fut), value=0.0)
            f_real = F.pad(f_real, (0, pad_fut), value=False)
        val_fut = val_fut.masked_fill(~obs_fut, 0.0)
        rel_fut = (((f_coords - t_last) / 2048.0).clamp(-4.0, 4.0)).masked_fill(~f_real, 0.0)

        f_coords_p = f_coords.view(b, n_fut, p)
        f_real_p = f_real.view(b, n_fut, p).float()
        fut_coords_p = (
            (f_coords_p * f_real_p).sum(dim=-1) / f_real_p.sum(dim=-1).clamp_min(1.0)
        ).unsqueeze(-1)  # (B, n_fut, 1)

        val_fut_p = val_fut.view(b, k, n_fut, p)
        obs_fut_p = obs_fut.view(b, k, n_fut, p)
        rel_fut_p = rel_fut.view(b, 1, n_fut, p).expand(b, k, n_fut, p)
        fut_feats = torch.cat((val_fut_p, obs_fut_p.float(), rel_fut_p), dim=-1).to(dtype)

        seg = self.seg_emb.to(dtype)
        h_ctx = self.patch_in(ctx_feats) + seg[0]
        h_fut = self.patch_in(fut_feats) + seg[1]
        h = torch.cat((h_ctx, h_fut), dim=2)  # (B, K, n_ctx + n_fut, d_patch)

        role = self.role_emb.to(dtype)
        if k == 1:
            h = h + role[:1][None, :, None, :]
        else:
            role_k = torch.cat((role[:1], role[1:].expand(k - 1, -1)), dim=0)
            h = h + role_k[None, :, None, :]

        ctx_valid = obs_ctx_p.any(dim=-1)
        fut_valid = obs_fut_p.any(dim=-1)
        patch_valid = torch.cat((ctx_valid, fut_valid), dim=2).clone()
        patch_valid[:, 0, :] = True

        for block in self.blocks:
            h = block(h, patch_valid)
        h_target = self.norm(h[:, 0])  # (B, n_ctx + n_fut, d_patch)

        gabor_vals = self.to_gabor(h_target).unsqueeze(1)  # (B, 1, L, d_tok)
        ctx_any = obs_ctx_p.any(dim=(1, 3))  # (B, n_ctx)
        fut_any = obs_fut_p.any(dim=(1, 3))  # (B, n_fut)
        gabor_mask = torch.cat((ctx_any, fut_any), dim=1).unsqueeze(1)  # (B, 1, L)
        fut_skip = self.fut_skip(h_target[:, n_ctx:])  # (B, n_fut, d_model)
        return gabor_vals, gabor_mask, ctx_coords_p, fut_coords_p, fut_skip

    def unpatch(self, patch_decoded: torch.Tensor, horizon: int) -> torch.Tensor:
        """Unpatch `(B, n_fut, d_model)` -> `(B, H, d_model)`."""
        b, n_fut, _ = patch_decoded.shape
        sub = F.gelu(self.unpatch_fc1(patch_decoded)).view(
            b, n_fut * self.patch_size, self.d_sub
        )
        return self.unpatch_fc2(sub[:, :horizon, :])

