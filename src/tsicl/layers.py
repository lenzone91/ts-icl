"""Value embeddings, feed-forward layers and attention over tokens or channels."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_key_mask(mask: torch.Tensor) -> torch.Tensor:
    """Keep a fallback key for empty rows so softmax never sees only -inf.

    The caller masks out missing channels after attention. Avoid branching
    on a device tensor, which would synchronize every attention layer.
    """
    first = mask[..., :1] | ~mask.any(dim=-1, keepdim=True)
    return torch.cat((first, mask[..., 1:]), dim=-1)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        # A single projection computes both halves of SiLU(gate) * value.
        self.fc1 = nn.Linear(d_model, 2 * d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc1(x).chunk(2, dim=-1)
        x = F.silu(gate) * value
        if self.dropout > 0.0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.fc2(x)


def ordered_quantiles(raw: torch.Tensor, anchor: int, spacing: float) -> torch.Tensor:
    """Integrate positive gaps outwards from the level closest to the median.

    Work in FP32 even under autocast. Scaling by the probability step keeps
    the initial spread comparable across grids with different resolutions.
    """
    raw = raw.float()
    center = raw[..., anchor : anchor + 1]
    lower = F.softplus(raw[..., :anchor]) * spacing
    upper = F.softplus(raw[..., anchor + 1 :]) * spacing
    left = center - lower.flip(-1).cumsum(-1).flip(-1)
    right = center + upper.cumsum(-1)
    return torch.cat((left, center, right), dim=-1)


class ICLBlock(nn.Module):
    """Read target and covariate columns separately, propagate temporally, then read future covariates."""

    def __init__(self, cfg):
        super().__init__()
        d, m = cfg.d_model, cfg.cell_dim
        self.heads = cfg.nhead
        self.dropout = cfg.dropout
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, m))
        self.cov_query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, m))
        self.fut_query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, m))
        self.null_key = nn.Parameter(torch.zeros(1, cfg.nhead, 1, m // cfg.nhead))
        self.read_out = nn.Linear(m, d, bias=False)
        self.cov_out = nn.Linear(m, d, bias=False)
        nn.init.normal_(self.cov_out.weight, std=0.01)
        self.temporal_norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff_norm = nn.LayerNorm(d)
        self.ff = FeedForward(d, cfg.d_ff, cfg.dropout)
        # Depth-scaled residual init keeps deep stacks near identity at step 0
        # while keeping read_out unattenuated so vertical memory wakes up fast.
        resid_std = 0.02 / math.sqrt(2 * cfg.num_latent_layers)
        nn.init.normal_(self.out.weight, std=resid_std)
        nn.init.zeros_(self.out.bias)
        nn.init.normal_(self.ff.fc2.weight, std=resid_std)
        nn.init.zeros_(self.ff.fc2.bias)

    def _read(self, q, cache):
        # Flatten batch and time. Each column has one query plus a zero-value null sink.
        key, value, mask = cache
        b, n, d = q.shape
        bn = b * n
        query = q.reshape(bn, self.heads, 1, -1)
        null_k = self.null_key.to(key.dtype).expand(bn, -1, -1, -1)
        null_v = torch.zeros_like(null_k)
        full_k = torch.cat((null_k, key), dim=2)
        full_v = torch.cat((null_v, value), dim=2)
        full_mask = torch.cat((mask.new_ones(bn, 1), mask), dim=1)
        read = F.scaled_dot_product_attention(
            query,
            full_k,
            full_v,
            attn_mask=full_mask[:, None, None],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return read.reshape(b, n, d)

    def forward(self, z, history, future, valid):
        b, n, d = z.shape
        a = valid.size(1)
        target_cache, cov_cache = history
        a_past = target_cache[0].size(0) // b
        # 1a. Past anchors read the target column alone (never diluted by K covariates).
        tgt_read = self.read_out(self._read(self.query(z[:, :a_past]), target_cache))
        z = torch.cat((z[:, :a_past] + tgt_read, z[:, a_past:]), dim=1)
        # 1b. All anchors optionally read covariate columns with a zero-value null sink.
        if cov_cache is not None:
            cov_read = self.cov_out(self._read(self.cov_query(z[:, :a]), cov_cache))
            z = torch.cat((z[:, :a] + cov_read, z[:, a:]), dim=1)

        # 2. All timestamps attend to anchors (past + future) alone.
        qkv = self.qkv(self.temporal_norm(z)).view(b, n, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        update = F.scaled_dot_product_attention(
            q,
            k[:, :, :a],
            v[:, :, :a],
            attn_mask=safe_key_mask(valid)[:, None, None],
            dropout_p=self.dropout if self.training else 0.0,
        )
        z = z + self.out(update.transpose(1, 2).reshape(b, n, d))

        # 3. Future queries read known future covariates, now conditioned on history.
        if future is not None:
            fut_read = self.read_out(self._read(self.fut_query(z[:, a:]), future))
            z = torch.cat((z[:, :a], z[:, a:] + fut_read), dim=1)

        return z + self.ff(self.ff_norm(z))


class DirectCovariateRetrieval(nn.Module):
    """Match future covariate profiles directly against all T past steps to retrieve target values."""

    def __init__(self, d_model: int, cell_dim: int, nhead: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.heads = nhead
        self.dropout = dropout
        self.cov_val = nn.Sequential(
            nn.Linear(1, cell_dim), nn.GELU(), nn.Linear(cell_dim, cell_dim)
        )
        self.q_proj = nn.Linear(cell_dim, cell_dim)
        self.z_norm = nn.LayerNorm(d_model)
        self.z_proj = nn.Linear(d_model, cell_dim, bias=False)
        self.k_proj = nn.Linear(cell_dim, cell_dim)
        self.v_proj = nn.Sequential(
            nn.Linear(1, cell_dim), nn.GELU(), nn.Linear(cell_dim, cell_dim)
        )
        self.null_key = nn.Parameter(torch.zeros(1, nhead, 1, cell_dim // nhead))
        self.out_proj = nn.Linear(cell_dim, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.01)

    def forward(
        self,
        z_fut: torch.Tensor,
        x_target_past: torch.Tensor,
        seen_target_past: torch.Tensor,
        x_cov: torch.Tensor,
        seen_cov: torch.Tensor,
        cov_signature: torch.Tensor,
    ) -> torch.Tensor:
        """Return (B, H, D) retrieved target features; zero where no future covariates exist."""
        b, h, _ = z_fut.shape
        t = x_target_past.size(1)
        # Aggregate observed covariates per timestamp with their enriched signatures (permutation-invariant).
        tok = self.cov_val(x_cov) + cov_signature[:, :, None, :]  # (B, K-1, T+H, m)
        mask_f = seen_cov.unsqueeze(-1).to(tok.dtype)
        count = seen_cov.sum(dim=1, keepdim=False).clamp_min(1).unsqueeze(-1).to(tok.dtype)
        c_all = (tok * mask_f).sum(dim=1) / count  # (B, T+H, m)
        c_past, c_fut = c_all[:, :t], c_all[:, t:]

        has_past_cov = seen_cov[:, :, :t].any(dim=1)
        has_fut_cov = seen_cov[:, :, t:].any(dim=1)
        past_valid = seen_target_past & has_past_cov  # (B, T)

        q = (self.q_proj(c_fut) + self.z_proj(self.z_norm(z_fut))).view(
            b, h, self.heads, -1
        ).transpose(1, 2)
        k = self.k_proj(c_past).view(b, t, self.heads, -1).transpose(1, 2)
        v = self.v_proj(x_target_past).view(b, t, self.heads, -1).transpose(1, 2)

        null_k = self.null_key.to(k.dtype).expand(b, -1, -1, -1)
        null_v = torch.zeros_like(null_k)
        full_k = torch.cat((null_k, k), dim=2)
        full_v = torch.cat((null_v, v), dim=2)
        full_mask = torch.cat((past_valid.new_ones(b, 1), past_valid), dim=1)

        read = F.scaled_dot_product_attention(
            q,
            full_k,
            full_v,
            attn_mask=full_mask[:, None, None],
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = read.transpose(1, 2).reshape(b, h, -1)
        out = out.masked_fill(~has_fut_cov.unsqueeze(-1), 0)
        return self.out_proj(out)
