"""Cross-channel pre-Gabor mixing and learned joint covariate matching for N26."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers import safe_key_mask


@torch.no_grad()
def channel_summary(
    x: torch.Tensor, observed: torch.Tensor, length: int
) -> torch.Tensor:
    """Compute leak-free history-only per-covariate descriptors `(B, C, 5)`."""
    y_h = x[:, :1, :length, 0].float()
    ym = observed[:, :1, :length]
    c_h = x[:, 1:, :length, 0].float()
    cm = observed[:, 1:, :length]
    both = ym & cm
    cnt = both.sum(-1, keepdim=True).clamp_min(1).float()

    y_mean = (y_h * both).sum(-1, keepdim=True) / cnt
    c_mean = (c_h * both).sum(-1, keepdim=True) / cnt
    dy = (y_h - y_mean) * both
    dc = (c_h - c_mean) * both
    y_std = (dy.square().sum(-1, keepdim=True) / cnt).add(1e-6).sqrt()
    c_std = (dc.square().sum(-1, keepdim=True) / cnt).add(1e-6).sqrt()
    corr_y = ((dy * dc).sum(-1, keepdim=True) / (cnt * y_std * c_std)).clamp(-1.0, 1.0)

    y2 = dy.square()
    y2_mean = (y2 * both).sum(-1, keepdim=True) / cnt
    dy2 = (y2 - y2_mean) * both
    y2_std = (dy2.square().sum(-1, keepdim=True) / cnt).add(1e-6).sqrt()
    corr_y2 = ((dy2 * dc).sum(-1, keepdim=True) / (cnt * y2_std * c_std)).clamp(
        -1.0, 1.0
    )

    if x.size(2) > length:
        has_fut = observed[:, 1:, length:].any(-1, keepdim=True).float()
    else:
        has_fut = torch.zeros_like(cnt)
    obs_frac = cm.float().mean(-1, keepdim=True)
    mad_ratio = ((dc.abs().sum(-1, keepdim=True) / cnt) / c_std).clamp(0.0, 2.0)
    return torch.cat((corr_y, corr_y2, has_fut, obs_frac, mad_ratio), dim=-1)


class CrossChannelMixer(nn.Module):
    """Per-timestamp nonlinear cross-channel interaction before the Gabor bank."""

    def __init__(self, d_tok: int, max_context_length: int) -> None:
        super().__init__()
        self.max_context_length = max(1, int(max_context_length))
        self.in_proj = nn.Linear(9, d_tok)
        self.gate_proj = nn.Linear(d_tok, d_tok)
        self.out_proj = nn.Linear(2 * d_tok, d_tok)

    def forward(
        self,
        x: torch.Tensor,
        observed: torch.Tensor,
        steps: torch.Tensor,
        target: torch.Tensor,
        length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y_seen, cov_seen = observed[:, :1], observed[:, 1:]
        t = steps[:, None] / self.max_context_length
        cov = x[:, 1:]
        y_val = x[:, :1].expand_as(cov)
        absent_y = (~y_seen[..., None]).to(cov.dtype).expand_as(cov)
        summary = (
            channel_summary(x, observed, length)
            .to(cov.dtype)[:, :, None, :]
            .expand(-1, -1, cov.size(2), -1)
        )
        inp = torch.cat((t.expand_as(cov), y_val, cov, absent_y, summary), dim=-1)
        h = F.silu(self.in_proj(inp))
        h = h.masked_fill(~cov_seen[..., None], 0)

        any_cov = cov_seen.any(1, keepdim=True)
        denom = cov_seen.sum(1, keepdim=True).clamp_min(1)[..., None].float()
        pool = h.float().sum(1, keepdim=True) / denom
        gate = F.silu(self.gate_proj(pool.to(h.dtype)))
        inter = (
            (h * gate).masked_fill(~cov_seen[..., None], 0).float().sum(1, keepdim=True)
            / denom
        )
        mixed = self.out_proj(torch.cat((pool, inter), dim=-1).to(h.dtype))
        mixed = mixed.masked_fill(~any_cov[..., None], 0)
        residual = target.masked_fill(~y_seen[..., None], 0)
        return residual + mixed.to(target.dtype), observed.any(1, keepdim=True)


class CovariateMemory(nn.Module):
    """Learned joint covariate-state retrieval over observed target history."""

    def __init__(
        self, d_tok: int, d_model: int, key_dim: int = 16, num_heads: int = 1
    ) -> None:
        super().__init__()
        self.key_dim = key_dim
        self.num_heads = int(num_heads)
        self.key_in = nn.Linear(6, key_dim)
        self.key_proj = nn.Linear(key_dim, self.num_heads * key_dim, bias=False)
        self.ch_gate = nn.Linear(5, self.num_heads)
        nn.init.zeros_(self.ch_gate.weight)
        nn.init.zeros_(self.ch_gate.bias)
        self.q_ctrl = nn.Linear(d_model, 2 * self.num_heads)
        nn.init.zeros_(self.q_ctrl.weight)
        with torch.no_grad():
            self.q_ctrl.bias.copy_(
                torch.tensor([0.0, -2.0]).repeat(self.num_heads)
            )
        self.value = nn.Linear(d_tok, self.num_heads * key_dim)
        self.out = nn.Linear(self.num_heads * key_dim, d_model, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(
        self,
        forecast: torch.Tensor,
        target_tokens: torch.Tensor,
        x: torch.Tensor,
        observed: torch.Tensor,
        context: torch.Tensor,
        length: int,
    ) -> torch.Tensor:
        b, h, d = forecast.shape
        if x.size(1) <= 1 or x.size(2) <= length:
            return forecast.new_zeros(b, h, d)

        dtype = target_tokens.dtype
        cov = x[:, 1:]
        obs_cov = observed[:, 1:]
        obs_past = obs_cov[:, :, :length]
        obs_fut = obs_cov[:, :, length:]
        usable = obs_past.any(dim=-1) & obs_fut.any(dim=-1)  # (B, C)
        if not usable.any():
            return forecast.new_zeros(b, h, d)

        nh = self.num_heads
        kd = self.key_dim
        c = cov.size(1)

        summary = channel_summary(x, observed, length).to(dtype)  # (B, C, 5)
        w_c = (
            F.softplus(self.ch_gate(summary).float()) * usable.float().unsqueeze(-1)
        )  # (B, C, nh)

        obs_fut_u = obs_fut & usable[:, :, None]  # (B, C, H)
        has_fut_step = obs_fut_u.any(dim=1)  # (B, H)
        # (B, H, nh)
        active_w = (
            (obs_fut_u.float().unsqueeze(-1) * w_c[:, :, None, :])
            .sum(dim=1)
            .clamp_min(1e-6)
        )

        k_in = torch.cat(
            (cov.to(dtype), summary[:, :, None, :].expand(-1, -1, cov.size(2), -1)),
            dim=-1,
        )
        k_all = self.key_proj(F.silu(self.key_in(k_in))) * obs_cov.to(dtype).unsqueeze(-1)
        k_all = k_all.view(b, c, cov.size(2), nh, kd)
        k_past = k_all[:, :, :length]  # (B, C, T, nh, kd)
        k_fut = k_all[:, :, length:]  # (B, C, H, nh, kd)

        ctrl = self.q_ctrl(forecast).float().view(b, h, nh, 2)
        has_f = has_fut_step.float()  # (B, H)
        temp = F.softplus(ctrl[..., 0]) * has_f.unsqueeze(-1)  # (B, H, nh)
        decay = F.softplus(ctrl[..., 1]) * has_f.unsqueeze(-1)  # (B, H, nh)

        # (B, C, H, nh)
        scale_ch = (w_c / math.sqrt(float(kd)))[:, :, None, :] * (
            temp / active_w
        )[:, None, :, :]
        q_ch = (
            (k_fut.float() * scale_ch.unsqueeze(-1))
            .permute(0, 3, 2, 1, 4)
            .reshape(b, nh, h, c * kd)
        )
        k_ch = (
            k_past.float()
            .permute(0, 3, 2, 1, 4)
            .reshape(b, nh, length, c * kd)
        )
        age = torch.log1p((-context[..., 0].float()).clamp_min(0.0))  # (B, T)
        query = torch.cat(
            (q_ch, decay.transpose(1, 2).unsqueeze(-1)), dim=-1
        ).to(dtype)
        key = torch.cat(
            (k_ch, -age[:, None, :, None].expand(b, nh, length, 1)), dim=-1
        ).to(dtype)

        v = self.value(target_tokens[:, :length]).view(b, length, nh, kd).transpose(1, 2)
        mask = observed[:, 0, :length]
        z = F.scaled_dot_product_attention(
            query.to(v),
            key.to(v),
            v,
            attn_mask=safe_key_mask(mask)[:, None, None],
            scale=1.0,
        )  # (B, nh, H, kd)
        z = z.transpose(1, 2).reshape(b, h, nh * kd)
        return self.out(z) * has_f.to(z.dtype).unsqueeze(-1)
