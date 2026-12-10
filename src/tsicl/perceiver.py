"""The augmented Perceiver V3.3.2 used for the Incite fine-tuning experiment."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PerceiverIOConfig:
    """Shape and quantile parameters of the V3.3.2 checkpoint."""

    d_model: int = 512
    nhead: int = 8
    d_ff: int = 2048
    num_latents: int = 96
    num_latent_layers: int = 4
    dropout: float = 0.0
    start_quantile: float = 0.01
    end_quantile: float = 0.99
    nb_quantiles: int = 99



class ScalarValueEncoding(nn.Module):
    """Scale-preserving embedding of `asinh`-compressed scalar values into `d_model`.

    Deliberately avoids LayerNorm so signal amplitude and sign are preserved cleanly.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.lin = nn.Linear(1, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.lin(values) + 0.5 * self.mlp(values)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc1(x))
        if self.dropout > 0.0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.fc2(x)


class MultiheadCrossAttention(nn.Module):
    """SDPA-backed multi-head cross-attention `(B, N_q, D) x (B, N_kv, D)` with optional continuous temporal bias."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.0,
        use_temporal_bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        # Learnable multi-scale Gaussian temporal affinity `-softplus(slope_h) * (t_q - t_kv)^2`:
        # spans from near-global (0.5) to sharp local (~200) across heads, breaking uniform-attention symmetry at step 0.
        self.temporal_log_slope: nn.Parameter | None = None
        if use_temporal_bias:
            init_slopes = torch.logspace(math.log10(0.5), math.log10(200.0), nhead, dtype=torch.float32)
            self.temporal_log_slope = nn.Parameter(init_slopes.log().view(1, nhead, 1, 1))

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
        q_coords: torch.Tensor | None = None,
        kv_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attend `q` `(B, N_q, D)` over `kv` `(B, N_kv, D)`.

        `kv_mask`: optional bool `(B, N_kv)` where `True` = valid key/value token.
        `q_coords`, `kv_coords`: optional `(B, N_q, 1)` and `(B, N_kv, 1)` coordinates for temporal bias.
        """
        B, Nq, D = q.shape
        Nkv = kv.shape[1]
        qh = self.q_proj(q).view(B, Nq, self.nhead, self.head_dim).transpose(1, 2)
        kvh = self.kv_proj(kv).view(B, Nkv, 2, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        kh, vh = kvh[0], kvh[1]

        attn_bias: torch.Tensor | None = None
        if self.temporal_log_slope is not None and q_coords is not None and kv_coords is not None:
            # Normalize by actual sequence span so multi-scale Gaussian slopes stay scale-invariant
            # across all sequence lengths (T=32 .. T=8192) on any grid_len.
            span = (kv_coords.float().amax(dim=1, keepdim=True) - kv_coords.float().amin(dim=1, keepdim=True)).clamp(
                min=1e-4
            )
            dt_norm = (q_coords.float() - kv_coords.float().transpose(1, 2)) / span  # (B, Nq, Nkv)
            slopes = self.temporal_log_slope.exp().clamp(max=1e4)  # (1, H, 1, 1)
            attn_bias = (-slopes * dt_norm.pow(2).unsqueeze(1)).to(qh.dtype)  # (B, H, Nq, Nkv)

        attn_mask: torch.Tensor | None = attn_bias
        if kv_mask is not None and not kv_mask.all():
            safe_mask = kv_mask
            all_false = ~safe_mask.any(dim=1, keepdim=True)
            if all_false.any():
                safe_mask = safe_mask.clone()
                safe_mask[:, :1] = safe_mask[:, :1] | all_false
            if attn_bias is not None:
                attn_mask = attn_bias.masked_fill(~safe_mask[:, None, None, :], float("-inf"))
            else:
                attn_mask = safe_mask[:, None, None, :]

        out = F.scaled_dot_product_attention(
            qh,
            kh,
            vh,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out_proj(out.transpose(1, 2).reshape(B, Nq, D))


class PreNormCrossBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ff: int,
        dropout: float = 0.0,
        use_temporal_bias: bool = False,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = MultiheadCrossAttention(d_model, nhead, dropout=dropout, use_temporal_bias=use_temporal_bias)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
        q_coords: torch.Tensor | None = None,
        kv_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = q + self.attn(
            self.norm_q(q), self.norm_kv(kv), kv_mask=kv_mask, q_coords=q_coords, kv_coords=kv_coords
        )
        q = q + self.ff(self.norm_ff(q))
        return q


class PreNormSelfBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_mask = None
        if key_mask is not None and not key_mask.all():
            safe = key_mask
            all_false = ~safe.any(dim=1, keepdim=True)
            if all_false.any():
                safe = safe.clone()
                safe[:, :1] = safe[:, :1] | all_false
            attn_mask = safe[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.out_proj(out.transpose(1, 2).reshape(B, N, D))
        x = x + self.ff(self.norm2(x))
        return x


class VariableAttention2D(nn.Module):
    """Inter-variate Pre-LN self-attention across the `K = 1 + C` channel rows at every latent position `m`.

    Mirrors TS-ICL v2's `VariableAttention`, but runs on `(B * M, K, D)` instead of `(B * T, K, D)` —
    strictly independent of sequence length `T` (`O(M * K^2)` instead of `O(T * K^2)`).
    """

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def forward(
        self,
        z: torch.Tensor,
        target_only: bool = False,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply inter-variate attention over `(B, K, M, D)` -> `(B, K, M, D)` (or `(B, 1, M, D)` if `target_only`).

        `kv_mask`: optional bool `(B, K, M)` where `True` = valid channel token at position `m` (channel 0 always valid).
        """
        B, K, M, D = z.shape
        x = z.permute(0, 2, 1, 3).reshape(B * M, K, D)  # (N, K, D)
        h = self.norm(x)
        N = B * M

        attn_mask: torch.Tensor | None = None
        if kv_mask is not None and not kv_mask.all():
            m_flat = kv_mask.permute(0, 2, 1).reshape(N, K)  # (N, K)
            all_false = ~m_flat.any(dim=1, keepdim=True)
            if all_false.any():
                m_flat = m_flat.clone()
                m_flat[:, :1] = m_flat[:, :1] | all_false
            attn_mask = m_flat[:, None, None, :]

        scale = self.head_dim**-0.5

        if target_only:
            w_q, w_kv = self.in_proj.weight.split([D, 2 * D], dim=0)
            q = F.linear(h[:, :1], w_q).view(N, 1, self.nhead, self.head_dim).transpose(1, 2)
            k, v = F.linear(h, w_kv).view(N, K, 2, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
            if K <= 64:
                # Explicit dot-product avoids cutlass SDPA's huge O(N) workspace bug when N = B*T >> K
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale
                if attn_mask is not None:
                    scores = scores.masked_fill(~attn_mask, float("-inf"))
                attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
                if self.dropout > 0.0 and self.training:
                    attn = F.dropout(attn, p=self.dropout, training=True)
                out = torch.matmul(attn, v)
            else:
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
                )
            y = x[:, :1] + self.out_proj(out.transpose(1, 2).reshape(N, 1, D))
            return y.view(B, M, 1, D).permute(0, 2, 1, 3)

        q, k, v = self.in_proj(h).view(N, K, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        if K <= 64:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
            if self.dropout > 0.0 and self.training:
                attn = F.dropout(attn, p=self.dropout, training=True)
            out = torch.matmul(attn, v)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
            )
        y = x + self.out_proj(out.transpose(1, 2).reshape(N, K, D))
        return y.view(B, M, K, D).permute(0, 2, 1, 3)


def compute_step_coords(
    coords: torch.Tensor, target_coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert raw continuous coordinates into dimensionless step-scale and span-normalized views.

    Anchored strictly on the context grid (`coords`) so target queries never leak into context
    normalization:
      - `t_step_* = (c - t_end) / dt_med`: dimensionless physical step units (`<= 0` in context,
        `> 0` in forecast, `<= 0` inside context for imputation). Invariant to `grid_len` and
        `[0, 1]` rescaling (`make_grid(8912)` and irregular `[0, 1]` grids share identical units).
      - `t_norm_* = (c - t_end) / span`: scale-invariant relative time in `[-1, 0]` (context)
        and clamped `[-2, 2]` (queries) for slow trends and log-recency temporal anchors.
    """
    t_min = coords.amin(dim=1, keepdim=True)
    t_end = coords.amax(dim=1, keepdim=True)
    span = (t_end - t_min).clamp(min=1e-6)

    if coords.shape[1] > 1:
        diffs = (coords[:, 1:] - coords[:, :-1]).abs().clamp(min=1e-7)
        dt_med = diffs.median(dim=1, keepdim=True).values.clamp(min=1e-7)
    else:
        dt_med = torch.ones_like(span)

    t_step_ctx = (coords - t_end) / dt_med
    t_step_fut = (target_coords - t_end) / dt_med
    t_norm_ctx = (coords - t_end) / span
    t_norm_fut = ((target_coords - t_end) / span).clamp(-2.0, 2.0)
    return t_step_ctx, t_step_fut, t_norm_ctx, t_norm_fut


class BandFourierEncoding(nn.Module):
    """Band-limited Fourier time encoding spanning `[min_cycles, max_cycles]` over unit-span coords."""

    def __init__(
        self,
        d_model: int,
        min_cycles: float = 0.25,
        max_cycles: float = 4.0,
        num_bands: int = 16,
        include_linear_t: bool = True,
    ) -> None:
        super().__init__()
        self.include_linear_t = include_linear_t
        freqs = (
            torch.logspace(math.log10(min_cycles), math.log10(max_cycles), num_bands, dtype=torch.float32)
            * (2.0 * math.pi)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = (1 if include_linear_t else 0) + 2 * num_bands
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        c = coords.float()
        angles = c * self.freqs
        parts = [c, torch.sin(angles), torch.cos(angles)] if self.include_linear_t else [torch.sin(angles), torch.cos(angles)]
        feats = torch.cat(parts, dim=-1)
        return self.proj(feats.to(self.proj[0].weight.dtype))


def _log_step_coord(t_step: torch.Tensor, max_steps: float = 8192.0) -> torch.Tensor:
    """Signed log-step coordinate `psi(t) = sign(t) * log1p(|t|) / log1p(8192)`.

    Maps `t_step = 0` to `0.0`, `-1..-24` to `-0.08..-0.36`, `-168` to `-0.57`, and `-8192` to `-1.0`.
    Gives 1-step boundary precision at `t_end` that is strictly invariant to total context length `T`.
    """
    scale = math.log1p(max_steps)
    return torch.sign(t_step) * (torch.log1p(t_step.abs()) / scale)


class GatedCausalGaborBankV33(nn.Module):
    """Strictly-Gated Constant-Q Causal Gabor Bank (`V3.3`).

    Fixes V3.2's un-gated `delta_pair` hijacking (where inactive `mid_bank` bins inflated to
    21.9x the Gabor signal and drowned `q_low` at `T = 8192`):
      1. Gates BOTH the raw projection and bounded learned refinement:
         `c_eff = gate * (c_raw + 0.5 * tanh(dc))` so silent frequencies emit exact zero.
      2. Expands calendar anchors to include `P = 96` (15-min daily solar), `P = 28, 21`
         (`24h x 168h` modulation sidebands), `P = 32, 16, 14, 4.8`, while keeping `omega` in fp32.
    """

    def __init__(
        self,
        d_model: int,
        num_latents: int = 32,
        min_period: float = 2.0,
        max_period: float = 2048.0,
        init_q_cycles: float = 6.0,
    ) -> None:
        super().__init__()
        self.M = num_latents
        self.d_model = d_model

        cal_periods = [
            365.0, 336.0, 168.0, 96.0, 84.0, 56.0, 52.0, 48.0, 42.0,
            33.6, 32.0, 30.0, 28.0, 24.0, 21.0, 16.0, 14.0, 12.0, 8.0, 7.0, 6.0, 4.8, 4.0, 3.5, 2.3333,
        ]
        cal_in = [p for p in cal_periods if min_period <= p <= max_period]
        if len(cal_in) >= num_latents:
            periods = torch.logspace(math.log10(min_period), math.log10(max_period), num_latents, dtype=torch.float32)
        else:
            n_log = num_latents - len(cal_in)
            log_p = torch.logspace(math.log10(min_period), math.log10(max_period), n_log).tolist()
            periods = torch.tensor(sorted(cal_in + log_p)[:num_latents], dtype=torch.float32)

        omega = (2.0 * math.pi) / periods
        self.register_buffer("omega", omega, persistent=True)
        self.raw_q = nn.Parameter(torch.full((num_latents,), math.log(init_q_cycles)))

        self.in_norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model, bias=False)
        self.pair_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.amp_proj = nn.Linear(2, d_model, bias=False)
        self.freq_emb = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.05)

        self.gate_head = nn.Linear(d_model, 1)
        nn.init.constant_(self.gate_head.bias, -2.5)
        self.delta_pair = nn.Linear(d_model, 2 * d_model, bias=False)
        nn.init.normal_(self.delta_pair.weight, std=0.01)
        self.scalar_gate_head = nn.Linear(d_model, 1)
        nn.init.constant_(self.scalar_gate_head.bias, -2.5)
        self.dec_scale = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _quadrature_dt(t_step: torch.Tensor) -> torch.Tensor:
        if t_step.shape[1] <= 1:
            return torch.ones_like(t_step)
        diffs = (t_step[:, 1:] - t_step[:, :-1]).abs().clamp(min=1e-4)
        left = torch.cat([diffs[:, :1], diffs], dim=1)
        right = torch.cat([diffs, diffs[:, -1:]], dim=1)
        return (0.5 * (left + right)).clamp(0.1, 10.0)

    def encode(
        self,
        val_tokens: torch.Tensor,
        t_step: torch.Tensor,
        mask: torch.Tensor | None = None,
        y_scalar: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
        """Project `(N, T, D)` (and optional 1D `y_scalar`) onto Constant-Q Causal Gabor latents."""
        h = self.in_proj(self.in_norm(val_tokens)).float()
        t_f = t_step.float()
        dt_w = self._quadrature_dt(t_f)
        if mask is not None:
            dt_w = dt_w * mask.float().unsqueeze(-1)

        omega = self.omega.float().view(1, 1, self.M)
        period = (2.0 * math.pi) / omega
        q_cycles = self.raw_q.exp().clamp(2.0, 24.0).view(1, 1, self.M)
        tau = (q_cycles * period).clamp(min=1.0)

        win = (t_f / tau).clamp(min=-30.0, max=0.0).exp() * dt_w
        denom = win.sum(dim=1, keepdim=True).clamp(min=1e-6).transpose(1, 2)
        win_t = win.transpose(1, 2)

        angles = t_f * omega
        cos_w = (angles.cos() * win).transpose(1, 2)
        sin_w = (angles.sin() * win).transpose(1, 2)
        cos_mean = cos_w.sum(dim=2, keepdim=True) / denom
        sin_mean = sin_w.sum(dim=2, keepdim=True) / denom

        mean_h = torch.bmm(win_t, h) / denom
        c_raw = (2.0 * torch.bmm(cos_w, h)) / denom - 2.0 * cos_mean * mean_h
        s_raw = (2.0 * torch.bmm(sin_w, h)) / denom - 2.0 * sin_mean * mean_h

        cy_raw: torch.Tensor | None = None
        sy_raw: torch.Tensor | None = None
        if y_scalar is not None:
            ys = y_scalar.float()
            t_s = t_f / 1000.0
            mean_y = torch.bmm(win_t, ys) / denom
            mean_t = torch.bmm(win_t, t_s) / denom
            mean_ty = torch.bmm(win_t, t_s * ys) / denom
            mean_t2 = torch.bmm(win_t, t_s * t_s) / denom
            var_t = (mean_t2 - mean_t * mean_t).clamp(min=1e-6)
            slope_y = ((mean_ty - mean_t * mean_y) / var_t).clamp(-50.0, 50.0)
            cos_t = (torch.bmm(cos_w, t_s) / denom) - cos_mean * mean_t
            sin_t = (torch.bmm(sin_w, t_s) / denom) - sin_mean * mean_t
            cy_raw = 2.0 * ((torch.bmm(cos_w, ys) / denom) - cos_mean * mean_y - slope_y * cos_t)
            sy_raw = 2.0 * ((torch.bmm(sin_w, ys) / denom) - sin_mean * mean_y - slope_y * sin_t)

        amp = (c_raw.pow(2).mean(dim=-1, keepdim=True) + s_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-8).sqrt()
        snr = amp / amp.mean(dim=1, keepdim=True).clamp(min=1e-4)
        amp_feats = torch.cat([torch.log1p(amp), torch.log1p(snr)], dim=-1)
        z_spec = (
            self.pair_proj(torch.cat([c_raw, s_raw], dim=-1).to(val_tokens.dtype))
            + self.amp_proj(amp_feats.to(val_tokens.dtype))
            + self.freq_emb.to(val_tokens.dtype)
        )
        return z_spec, (c_raw, s_raw, cy_raw, sy_raw)

    def decode(
        self,
        z_spectral: torch.Tensor,
        raw_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
        t_step_query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Strictly gated phase-locked synthesis in both D-dim feature space and 1D scalar space."""
        _, M, D = z_spectral.shape
        c_raw, s_raw, cy_raw, sy_raw = raw_state

        gate = torch.sigmoid(self.gate_head(z_spectral)).float()
        dcs = self.delta_pair(z_spectral).float()
        dc = 0.5 * torch.tanh(dcs[..., :D])
        ds = 0.5 * torch.tanh(dcs[..., D:])
        c_eff = gate * (c_raw + dc)
        s_eff = gate * (s_raw + ds)

        omega = self.omega.float().view(1, 1, M)
        angles = t_step_query.float() * omega
        cos_q, sin_q = angles.cos(), angles.sin()
        out_feat = torch.bmm(cos_q, c_eff) + torch.bmm(sin_q, s_eff)
        out_feat = (out_feat * (self.dec_scale.float() / math.sqrt(M))).to(z_spectral.dtype)

        y_wave: torch.Tensor | None = None
        if cy_raw is not None and sy_raw is not None:
            sgate = torch.sigmoid(self.scalar_gate_head(z_spectral)).float()
            y_wave = torch.bmm(cos_q, sgate * cy_raw) + torch.bmm(sin_q, sgate * sy_raw)
        return out_feat, y_wave


class CausalMultiScaleEMA(nn.Module):
    """Exact O(T) multi-scale causal level, dimensionless slope, and local volatility summary.

    Anchors the recent operating level across `tau in {4, 16, 64, 256, 1024, 4096}` steps so long
    contexts (`T = 8192`) with seasonal/annual drift never pull forecasts back toward the global mean.
    """

    def __init__(self, d_model: int, taus: tuple[float, ...] = (4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0)) -> None:
        super().__init__()
        self.register_buffer("taus", torch.tensor(taus, dtype=torch.float32), persistent=False)
        self.n_scales = len(taus)
        self.proj = nn.Sequential(
            nn.Linear(self.n_scales * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ln = nn.LayerNorm(d_model)

    def forward(
        self, y_asinh: torch.Tensor, t_step: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Returns normalized scale-invariant summary embedding `(B, 1, D)`."""
        ys = y_asinh.float()
        tf = t_step.float()
        taus = self.taus.view(1, 1, self.n_scales)
        w = (tf / taus).clamp(min=-30.0, max=0.0).exp()
        if mask is not None:
            w = w * mask.float().unsqueeze(-1)
        wt = w.transpose(1, 2)  # (B, S, T)
        denom = wt.sum(dim=2, keepdim=True).clamp(min=1e-6)

        mu = torch.bmm(wt, ys) / denom
        u = (tf / taus).clamp(min=-30.0, max=0.0).transpose(1, 2)
        mu_u = (wt * u).sum(dim=2, keepdim=True) / denom
        var_u = ((wt * (u - mu_u).pow(2)).sum(dim=2, keepdim=True) / denom).clamp(min=1e-4)
        ys_exp = ys.transpose(1, 2)
        cov_uy = (wt * (u - mu_u) * (ys_exp - mu)).sum(dim=2, keepdim=True) / denom
        slope = (cov_uy / var_u).clamp(-5.0, 5.0)
        sd = (((wt * (ys_exp - mu).pow(2)).sum(dim=2, keepdim=True) / denom) + 1e-6).sqrt()

        feats = torch.cat([mu.squeeze(-1), slope.squeeze(-1), torch.log1p(sd.squeeze(-1))], dim=-1)
        return self.ln(self.proj(feats.to(y_asinh.dtype))).unsqueeze(1)


def _exponential_prefix(decay: torch.Tensor, updates: torch.Tensor) -> torch.Tensor:
    """Apply the recurrence state[t] = decay[t] * state[t-1] + updates[t].

    Compose adjacent updates, scan the pairs, then reconstruct the even
    positions. Every level halves the work and the decays stay in [0, 1].
    """
    length = updates.shape[1]
    if length <= 1:
        return updates
    even_decay, odd_decay = decay[:, ::2], decay[:, 1::2]
    even_update, odd_update = updates[:, ::2], updates[:, 1::2]
    pairs = odd_update.shape[1]
    odd_state = _exponential_prefix(
        odd_decay * even_decay[:, :pairs],
        odd_update + odd_decay * even_update[:, :pairs],
    )
    prev_odd = F.pad(odd_state, (0, 0, 1, 0))[:, :even_update.shape[1]]
    even_state = even_update + even_decay * prev_odd
    interleaved = torch.stack((even_state[:, :pairs], odd_state), dim=2).flatten(1, 2)
    return torch.cat((interleaved, even_state[:, pairs:]), dim=1)


def _causal_local_level(
    values: torch.Tensor, times: torch.Tensor, mask: torch.Tensor | None, tau: float = 168.0
) -> torch.Tensor:
    """Normalized exponential mean over observed values up to each timestamp."""
    steps = times.float().diff(dim=1, prepend=times[:, :1].float())
    decay = (-steps.clamp_min(0.0) / tau).exp()
    observed = torch.isfinite(values)
    if mask is not None:
        observed = observed & mask.unsqueeze(-1)
    safe_values = torch.where(observed, values.float(), 0.0)
    weights = observed.float()
    numerator, mass = _exponential_prefix(decay, torch.cat((safe_values, weights), dim=-1)).split(1, dim=-1)
    return (numerator / mass.clamp_min(1e-8)).to(values.dtype)


class CausalPhaseFoldingBank(nn.Module):
    """100% Pure-O(T) Causal Periodic Phase-Folding Bank.

    Selects the top-K dominant periods from the Gabor scalar power spectra (`k_high` from
    `high_bank` and `k_mid` from `mid_bank`, with frequency-ratio NMS and `T_span >= 1.8 * P`),
    then folds the causally linearly-detrended target `y_det(t)` onto circular von Mises phase
    prototypes `theta_m in [0, 2*pi)` with Constant-Q causal recency weights.

    Recovers sharp non-sinusoidal periodic templates (flat 5d/2d weekday-weekend drops,
    Saturday-vs-Sunday differences, P=96 daytime solar bell curves, P=7 retail cycles) in
    strict O(K * M_phi * T) with zero `local_k` and zero target-query leakage.
    """

    def __init__(
        self,
        d_model: int,
        k_high: int = 2,
        k_mid: int = 2,
        m_phi_high: int = 32,
        m_phi_mid: int = 56,
        mid_kappa_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.k_high = k_high
        self.k_mid = k_mid
        self.k_tot = k_high + k_mid
        self.m_phi_high = m_phi_high
        self.m_phi_mid = m_phi_mid
        self.mid_kappa_scale = mid_kappa_scale

        self.register_buffer("theta_high", torch.linspace(0.0, 2.0 * math.pi, m_phi_high + 1)[:-1], persistent=False)
        self.register_buffer("theta_mid", torch.linspace(0.0, 2.0 * math.pi, m_phi_mid + 1)[:-1], persistent=False)

        self.log_kappa_high = nn.Parameter(torch.tensor(math.log(24.0)))
        self.log_kappa_mid = nn.Parameter(torch.tensor(math.log(48.0)))
        self.log_q_high = nn.Parameter(torch.tensor(math.log(6.0)))
        self.log_q_mid = nn.Parameter(torch.tensor(math.log(4.0)))

        self.cue_proj = nn.Linear(4, d_model)
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.constant_(self.gate_mlp[-1].bias, -2.5)

        self.out_proj = nn.Sequential(
            nn.Linear(self.k_tot * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_ln = nn.LayerNorm(d_model)
        self.val_enc = ScalarValueEncoding(d_model)

    @staticmethod
    def _select_top_periods(
        omega_bank: torch.Tensor,
        cy_raw: torch.Tensor,
        sy_raw: torch.Tensor,
        t_span: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pick top-K distinct periods per series with 15% ratio NMS and `T_span >= 1.8 * P`."""
        omega = omega_bank.float()
        periods = (2.0 * math.pi) / omega
        amp = (cy_raw.pow(2) + sy_raw.pow(2) + 1e-10).sqrt().squeeze(-1)
        valid_p = t_span.unsqueeze(1) >= (1.8 * periods.unsqueeze(0))
        score = torch.where(valid_p, amp, torch.full_like(amp, -1.0))

        sel_omegas = []
        sel_valid = []
        for _ in range(k):
            best_val, best_idx = score.max(dim=1)
            best_om = omega[best_idx]
            sel_omegas.append(best_om)
            sel_valid.append(best_val > 0.0)
            best_p = (2.0 * math.pi) / best_om.unsqueeze(1)
            near = (periods.unsqueeze(0) / best_p - 1.0).abs() < 0.15
            score = score.masked_fill(near, -1.0)
        return torch.stack(sel_omegas, dim=1), torch.stack(sel_valid, dim=1)

    def _fold_bank(
        self,
        y_asinh: torch.Tensor,
        t_step_ctx: torch.Tensor,
        t_step_fut: torch.Tensor,
        mask: torch.Tensor | None,
        sel_omega: torch.Tensor,
        sel_valid: torch.Tensor,
        theta: torch.Tensor,
        log_kappa: torch.Tensor,
        log_q: torch.Tensor,
        kappa_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T_ctx, _ = y_asinh.shape
        T_q = t_step_fut.shape[1]
        K = sel_omega.shape[1]
        Mp = theta.shape[0]

        ys = y_asinh.float().unsqueeze(1).expand(B, K, T_ctx, 1).reshape(B * K, T_ctx, 1)
        tf = t_step_ctx.float().unsqueeze(1).expand(B, K, T_ctx, 1).reshape(B * K, T_ctx, 1)
        tq = t_step_fut.float().unsqueeze(1).expand(B, K, T_q, 1).reshape(B * K, T_q, 1)
        om = sel_omega.reshape(B * K, 1, 1)
        per = (2.0 * math.pi) / om
        q_cyc = log_q.exp().clamp(2.0, 16.0)
        tau = (q_cyc * per).clamp(min=2.0)

        win = (tf / tau).clamp(min=-25.0, max=0.0).exp()
        if mask is not None:
            m_f = mask.float().unsqueeze(1).expand(B, K, T_ctx).reshape(B * K, T_ctx, 1)
            win = win * m_f
        denom_w = win.sum(dim=1, keepdim=True).clamp(min=1e-6)

        t_s = tf / tau.clamp(min=1.0)
        mu_y = (win * ys).sum(dim=1, keepdim=True) / denom_w
        mu_t = (win * t_s).sum(dim=1, keepdim=True) / denom_w
        var_t = ((win * (t_s - mu_t).pow(2)).sum(dim=1, keepdim=True) / denom_w).clamp(min=1e-4)
        slope = (((win * (t_s - mu_t) * (ys - mu_y)).sum(dim=1, keepdim=True) / denom_w) / var_t).clamp(-10.0, 10.0)
        y_det = ys - (mu_y + slope * (t_s - mu_t))

        kappa = log_kappa.exp().clamp(4.0, 160.0) * kappa_scale
        phi_ctx = tf * om
        k_ctx = (kappa * (torch.cos(phi_ctx - theta.view(1, 1, Mp)) - 1.0)).clamp(min=-25.0).exp()
        kw = (k_ctx * win).transpose(1, 2)
        bin_mass = kw.sum(dim=2, keepdim=True)
        proto_y = torch.bmm(kw, y_det) / (bin_mass + 0.05)

        k_ctx_norm = k_ctx / k_ctx.sum(dim=2, keepdim=True).clamp(min=1e-6)
        y_hat_ctx = torch.bmm(k_ctx_norm, proto_y)

        phi_fut = tq * om
        k_fut = (kappa * (torch.cos(phi_fut - theta.view(1, 1, Mp)) - 1.0)).clamp(min=-25.0).exp()
        k_fut_norm = k_fut / k_fut.sum(dim=2, keepdim=True).clamp(min=1e-6)
        y_hat_fut = torch.bmm(k_fut_norm, proto_y)

        var_tot = ((win * y_det.pow(2)).sum(dim=1, keepdim=True) / denom_w).clamp(min=1e-5)
        var_res = (win * (y_det - y_hat_ctx).pow(2)).sum(dim=1, keepdim=True) / denom_w
        r2 = (1.0 - var_res / var_tot).clamp(0.0, 1.0).view(B, K, 1)
        amp_fold = (proto_y.pow(2).mean(dim=1, keepdim=True) + 1e-8).sqrt().view(B, K, 1)

        v_mask = sel_valid.float().view(B, K, 1)
        y_hat_ctx = y_hat_ctx.view(B, K, T_ctx) * v_mask
        y_hat_fut = y_hat_fut.view(B, K, T_q) * v_mask
        r2 = r2 * v_mask
        amp_fold = amp_fold * v_mask
        cues = torch.cat(
            [
                r2,
                torch.log1p(amp_fold),
                torch.log1p((denom_w.view(B, K, 1) / per.view(B, K, 1)).clamp(min=0.0)) * v_mask,
                (torch.log(per.view(B, K, 1).clamp(min=1.0)) / 8.0) * v_mask,
            ],
            dim=-1,
        )
        return y_hat_ctx, y_hat_fut, r2, cues

    def forward(
        self,
        y_asinh: torch.Tensor,
        t_step_ctx: torch.Tensor,
        t_step_fut: torch.Tensor,
        mask: torch.Tensor | None,
        omega_high: torch.Tensor,
        raw_high: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
        omega_mid: torch.Tensor,
        raw_mid: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
        z_summary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(q_phase (B, T_q, D), y_phase_fut (B, T_q, 1), y_phase_ctx (B, T_ctx, 1))`."""
        B, T_ctx, _ = y_asinh.shape
        T_q = t_step_fut.shape[1]
        if mask is not None:
            t_obs_min = torch.where(
                mask, t_step_ctx.squeeze(-1).float(), torch.zeros_like(t_step_ctx.squeeze(-1).float())
            ).min(dim=1).values
            t_span = (-t_obs_min).clamp(min=0.0)
        else:
            t_span = (-t_step_ctx[:, 0, 0].float()).clamp(min=0.0)

        assert raw_high[2] is not None and raw_high[3] is not None
        assert raw_mid[2] is not None and raw_mid[3] is not None
        om_h, val_h = self._select_top_periods(omega_high, raw_high[2], raw_high[3], t_span, self.k_high)
        om_m, val_m = self._select_top_periods(omega_mid, raw_mid[2], raw_mid[3], t_span, self.k_mid)

        yc_h, yf_h, r2_h, cues_h = self._fold_bank(
            y_asinh, t_step_ctx, t_step_fut, mask, om_h, val_h, self.theta_high, self.log_kappa_high, self.log_q_high
        )
        mid_args = (
            y_asinh, t_step_ctx, t_step_fut, mask, om_m, val_m,
            self.theta_mid, self.log_kappa_mid, self.log_q_mid, self.mid_kappa_scale,
        )
        # Recompute the dense phase kernels on large fine-grid training batches.
        if self.mid_kappa_scale > 1 and self.training and torch.is_grad_enabled() and B * T_ctx >= 4096:
            yc_m, yf_m, r2_m, cues_m = torch.utils.checkpoint.checkpoint(
                self._fold_bank, *mid_args, use_reentrant=False
            )
        else:
            yc_m, yf_m, r2_m, cues_m = self._fold_bank(*mid_args)


        y_ctx_all = torch.cat([yc_h, yc_m], dim=1)
        y_fut_all = torch.cat([yf_h, yf_m], dim=1)
        r2_all = torch.cat([r2_h, r2_m], dim=1)
        cues_all = torch.cat([cues_h, cues_m], dim=1)

        g_in = self.cue_proj(cues_all.to(z_summary.dtype)) + z_summary.unsqueeze(1)
        gates = torch.sigmoid(self.gate_mlp(g_in)).float()

        y_phase_fut = (gates * y_fut_all).sum(dim=1).unsqueeze(-1).clamp(-10.0, 10.0)
        y_phase_ctx = (gates * y_ctx_all).sum(dim=1).unsqueeze(-1).clamp(-10.0, 10.0)

        step_feats = torch.cat(
            [
                y_fut_all.transpose(1, 2),
                (gates * y_fut_all).transpose(1, 2),
                r2_all.transpose(1, 2).expand(B, T_q, self.k_tot),
            ],
            dim=-1,
        )
        q_phase = self.out_ln(self.out_proj(step_feats.to(z_summary.dtype))) + self.val_enc(
            y_phase_fut.to(z_summary.dtype)
        )
        return q_phase, y_phase_fut, y_phase_ctx


class ValueSpaceFunctionalBranchV2(nn.Module):
    """Strictly-O(C * M_func * T) Upgraded Functional Covariate Branch (`V3.3`).

    Fixes all 4 bottlenecks diagnosed in V3.2's `ValueSpaceFunctionalBranch`:
      1. **Multi-scale 1D temporal covariate context** on `[cov_ctx, cov_fut]` (zero target leakage):
         instantaneous `x(t)`, backward ramps `dx_-1, dx_-6`, lead-1 transition `dx_+1` (pre-closure
         spike), and causal thermal-inertia EMAs (`ema6 - x`, `ema24 - x`).
      2. **Multi-bandwidth Laplace value-distance kernel bias** `-gamma_h * |x - grid_m|` on BOTH
         encode and decode (`gamma in [1..16]`): locks binary indicators (`Open=0`, `Promo=1`) onto
         exact prototypes with zero blur while giving continuous covariates sharp kernel regression.
      3. **Dual target binding** (`y_asinh` + deseasonalized residual `y_res = y_asinh - y_periodic_ctx`)
         plus exact per-channel correlation cues `[corr(x, y), corr(x, y_res), obs_frac]`.
      4. **FiLM multiplicative + additive horizon fusion** `(1 + tanh(gate)) * q_target + fused` so
         zero-gate covariates (`Open=0`) cleanly zero out seasonal waves.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ff: int,
        num_func_latents: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.M = num_func_latents
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        var_nhead = max(1, nhead // 2)

        # Orthogonal (recency_tau x value_sharpness) head grid:
        # Pair sharp (gamma=14) and smooth (gamma=2.5) value kernels at EVERY recency scale
        # (short 24, weekly 168, medium 1024, and global tau=inf) so non-stationary series at T=8192
        # still get razor-sharp short-term covariate lookups!
        n_pairs = max(1, nhead // 2)
        n_rec_pairs = max(1, n_pairs - 1) if n_pairs > 1 else 1
        pair_taus = torch.logspace(math.log10(24.0), math.log10(1024.0), n_rec_pairs, dtype=torch.float32)
        if nhead >= 2 and n_pairs > 1:
            init_taus = pair_taus.repeat_interleave(2)  # e.g. [24, 24, 168, 168, 1024, 1024] (+ 2 global)
        else:
            init_taus = pair_taus
        self.n_rec_heads = int(init_taus.numel())
        self.recency_log_tau = nn.Parameter(init_taus.log())

        init_gammas = torch.tensor(
            [14.0 if (h % 2 == 0) else 2.5 for h in range(nhead)], dtype=torch.float32
        )
        self.enc_val_log_gamma = nn.Parameter(init_gammas.log())
        self.dec_val_log_gamma = nn.Parameter(init_gammas.log())

        for name, ksz, tau in [("ema6_ker", 19, 6.0), ("ema24_ker", 37, 16.0)]:
            idx = torch.arange(ksz - 1, -1, -1, dtype=torch.float32)
            ker = (-idx / tau).exp()
            ker = ker / ker.sum()
            self.register_buffer(name, ker.view(1, 1, ksz), persistent=False)

        self.val_enc = ScalarValueEncoding(d_model)
        self.temp_cov_proj = nn.Sequential(
            nn.Linear(6, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.normal_(self.temp_cov_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.temp_cov_proj[-1].bias)

        self.tgt_bind_enc = ScalarValueEncoding(d_model)
        self.res_bind_enc = ScalarValueEncoding(d_model)
        self.corr_cue_proj = nn.Linear(3, d_model)

        grid = torch.linspace(-3.2, 3.2, num_func_latents, dtype=torch.float32).view(1, num_func_latents, 1)
        self.register_buffer("val_grid", grid, persistent=False)
        self.proto_offset = nn.Parameter(torch.randn(1, num_func_latents, d_model) * 0.05)

        self.enc_norm_q = nn.LayerNorm(d_model)
        self.enc_norm_k = nn.LayerNorm(d_model)
        self.enc_norm_v = nn.LayerNorm(d_model)
        self.enc_q = nn.Linear(d_model, d_model, bias=False)
        self.enc_k = nn.Linear(d_model, d_model, bias=False)
        self.enc_v = nn.Linear(d_model, d_model, bias=False)
        self.enc_out = nn.Linear(d_model, d_model, bias=False)
        self.enc_ff_norm = nn.LayerNorm(d_model)
        self.enc_ff = FeedForward(d_model, d_ff, dropout=dropout)

        self.proc_self = PreNormSelfBlock(d_model, nhead, d_ff, dropout=dropout)
        self.proc_var = VariableAttention2D(d_model, nhead=var_nhead, dropout=dropout)
        self.proc_ln = nn.LayerNorm(d_model)

        self.dec_norm_q = nn.LayerNorm(d_model)
        self.dec_norm_kv = nn.LayerNorm(d_model)
        self.dec_q = nn.Linear(d_model, d_model, bias=False)
        self.dec_k = nn.Linear(d_model, d_model, bias=False)
        self.dec_v = nn.Linear(d_model, d_model, bias=False)
        self.dec_out = nn.Linear(d_model, d_model, bias=False)
        self.dec_ff_norm = nn.LayerNorm(d_model)
        self.dec_ff = FeedForward(d_model, d_ff, dropout=dropout)

        self.fuse_var1 = VariableAttention2D(d_model, nhead=var_nhead, dropout=dropout)
        self.fuse_ff1_norm = nn.LayerNorm(d_model)
        self.fuse_ff1 = FeedForward(d_model, d_ff, dropout=dropout)
        self.fuse_var2 = VariableAttention2D(d_model, nhead=var_nhead, dropout=dropout)
        self.fuse_ff2_norm = nn.LayerNorm(d_model)
        self.fuse_ff2 = FeedForward(d_model, d_ff, dropout=dropout)
        self.film_gate = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.film_gate.weight)
        nn.init.zeros_(self.film_gate.bias)

    def _causal_ema(self, x: torch.Tensor, obs: torch.Tensor, ker: torch.Tensor) -> torch.Tensor:
        ksz = ker.shape[-1]
        xp = F.pad(x * obs, (ksz - 1, 0))
        op = F.pad(obs, (ksz - 1, 0))
        num = F.conv1d(xp, ker)
        den = F.conv1d(op, ker).clamp(min=1e-4)
        return torch.where(obs > 0.5, num / den, x)

    def _extract_temporal_cov_feats(
        self,
        cov_ctx: torch.Tensor,
        ctx_obs: torch.Tensor,
        cov_fut: torch.Tensor,
        fut_obs: torch.Tensor,
        is_imputation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, T_ctx, _ = cov_ctx.shape
        H = cov_fut.shape[2]
        if is_imputation:
            x_all = cov_ctx.squeeze(-1).reshape(B * C, 1, T_ctx).float()
            o_all = ctx_obs.reshape(B * C, 1, T_ctx).float()
        else:
            x_all = torch.cat([cov_ctx, cov_fut], dim=2).squeeze(-1).reshape(B * C, 1, T_ctx + H).float()
            o_all = torch.cat([ctx_obs, fut_obs], dim=2).reshape(B * C, 1, T_ctx + H).float()
        x_all = x_all * o_all

        def _lag(arr: torch.Tensor, mask_a: torch.Tensor, k: int) -> torch.Tensor:
            if arr.shape[-1] <= k:
                return torch.zeros_like(arr)
            shifted = F.pad(arr[..., :-k], (k, 0))
            m_sh = F.pad(mask_a[..., :-k], (k, 0))
            return torch.where((mask_a > 0.5) & (m_sh > 0.5), arr - shifted, torch.zeros_like(arr))

        def _lead1(arr: torch.Tensor, mask_a: torch.Tensor) -> torch.Tensor:
            if arr.shape[-1] <= 1:
                return torch.zeros_like(arr)
            shifted = F.pad(arr[..., 1:], (0, 1))
            m_sh = F.pad(mask_a[..., 1:], (0, 1))
            return torch.where((mask_a > 0.5) & (m_sh > 0.5), shifted - arr, torch.zeros_like(arr))

        dx1 = _lag(x_all, o_all, 1)
        dx6 = _lag(x_all, o_all, 6)
        dx_lead = _lead1(x_all, o_all)
        ema6 = self._causal_ema(x_all, o_all, self.ema6_ker) - x_all
        ema24 = self._causal_ema(x_all, o_all, self.ema24_ker) - x_all

        feats = torch.cat([x_all, dx1, dx6, dx_lead, ema6, ema24], dim=1).transpose(1, 2).clamp(-10.0, 10.0)
        feats_t = feats.to(cov_ctx.dtype)
        if is_imputation:
            return feats_t, feats_t
        return feats_t[:, :T_ctx], feats_t[:, T_ctx:]

    def _xattn_encode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_mask: torch.Tensor,
        x_ctx: torch.Tensor,
        t_step_ctx: torch.Tensor | None,
    ) -> torch.Tensor:
        N, Nq, D = q.shape
        Nkv = k.shape[1]
        qh = self.enc_q(self.enc_norm_q(q)).view(N, Nq, self.nhead, self.head_dim).transpose(1, 2)
        kh = self.enc_k(self.enc_norm_k(k)).view(N, Nkv, self.nhead, self.head_dim).transpose(1, 2)
        vh = self.enc_v(self.enc_norm_v(v)).view(N, Nkv, self.nhead, self.head_dim).transpose(1, 2)

        safe = kv_mask
        all_f = ~safe.any(dim=1, keepdim=True)
        if all_f.any():
            safe = safe.clone()
            safe[:, :1] = safe[:, :1] | all_f

        gammas = self.enc_val_log_gamma.exp().clamp(0.25, 32.0).view(1, self.nhead, 1, 1)
        v_dist = (self.val_grid.float() - x_ctx.float().transpose(1, 2)).abs()
        attn_bias = (-gammas * v_dist.unsqueeze(1)).clamp(min=-25.0, max=0.0)

        if t_step_ctx is not None:
            rec_rates = 1.0 / self.recency_log_tau.exp().clamp(6.0, 4096.0)
            if self.n_rec_heads < self.nhead:
                zeros = torch.zeros(self.nhead - self.n_rec_heads, device=rec_rates.device, dtype=rec_rates.dtype)
                rates = torch.cat([rec_rates, zeros], dim=0)
            else:
                rates = rec_rates
            t_neg = t_step_ctx.float().squeeze(-1).clamp(max=0.0)
            rec_bias = (t_neg[:, None, None, :] * rates.view(1, self.nhead, 1, 1)).clamp(min=-20.0, max=0.0)
            attn_bias = attn_bias + rec_bias

        if all_f.any():
            attn_bias = torch.where(all_f[:, None, None, :], torch.zeros_like(attn_bias), attn_bias)
        attn_bias = attn_bias.masked_fill(~safe[:, None, None, :], -1e4)

        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=attn_bias.to(qh.dtype), dropout_p=self.dropout if self.training else 0.0
        )
        return self.enc_out(out.transpose(1, 2).reshape(N, Nq, D))

    def _xattn_decode(self, q: torch.Tensor, kv: torch.Tensor, x_fut: torch.Tensor) -> torch.Tensor:
        N, H, D = q.shape
        M = kv.shape[1]
        qh = self.dec_q(self.dec_norm_q(q)).view(N, H, self.nhead, self.head_dim).transpose(1, 2)
        kv_n = self.dec_norm_kv(kv)
        kh = self.dec_k(kv_n).view(N, M, self.nhead, self.head_dim).transpose(1, 2)
        vh = self.dec_v(kv_n).view(N, M, self.nhead, self.head_dim).transpose(1, 2)

        gammas = self.dec_val_log_gamma.exp().clamp(0.25, 32.0).view(1, self.nhead, 1, 1)
        v_dist = (x_fut.float() - self.val_grid.float().transpose(1, 2)).abs()
        attn_bias = (-gammas * v_dist.unsqueeze(1)).clamp(min=-25.0, max=0.0)
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=attn_bias.to(qh.dtype), dropout_p=self.dropout if self.training else 0.0
        )
        return self.dec_out(out.transpose(1, 2).reshape(N, H, D))

    def forward(
        self,
        q_target: torch.Tensor,
        y_ctx_asinh: torch.Tensor,
        y_res_ctx: torch.Tensor,
        cov_ctx_asinh: torch.Tensor,
        cov_fut_asinh: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        t_step_ctx: torch.Tensor | None = None,
        is_imputation: bool = False,
    ) -> torch.Tensor:
        """Fuse temporal, sharp-kernel, residual-bound covariate functions into `q_target (B, T_q, D)`."""
        B, C, T_ctx, _ = cov_ctx_asinh.shape
        H = cov_fut_asinh.shape[2]
        D = self.d_model

        ctx_obs = torch.isfinite(cov_ctx_asinh[..., 0])
        pair_obs = ctx_obs & tgt_mask.unsqueeze(1) if tgt_mask is not None else ctx_obs
        fut_obs = torch.isfinite(cov_fut_asinh[..., 0])

        c_ctx_safe = torch.where(ctx_obs.unsqueeze(-1), cov_ctx_asinh, torch.zeros_like(cov_ctx_asinh))
        c_fut_safe = torch.where(fut_obs.unsqueeze(-1), cov_fut_asinh, torch.zeros_like(cov_fut_asinh))

        f_ctx, f_fut = self._extract_temporal_cov_feats(
            c_ctx_safe, ctx_obs, c_fut_safe, fut_obs, is_imputation=is_imputation
        )

        c_ctx_flat = c_ctx_safe.reshape(B * C, T_ctx, 1)
        c_fut_flat = c_fut_safe.reshape(B * C, H, 1)
        pair_flat = pair_obs.reshape(B * C, T_ctx)

        k_tok = self.val_enc(c_ctx_flat) + self.temp_cov_proj(f_ctx)
        y_bind = self.tgt_bind_enc(y_ctx_asinh).unsqueeze(1).expand(B, C, T_ctx, D).reshape(B * C, T_ctx, D)
        r_bind = self.res_bind_enc(y_res_ctx).unsqueeze(1).expand(B, C, T_ctx, D).reshape(B * C, T_ctx, D)
        v_tok = k_tok + y_bind + r_bind

        # Per-channel context correlation cues `[corr(x, y), corr(x, y_res), obs_frac]`
        pf = pair_flat.float().unsqueeze(-1)
        p_den = pf.sum(dim=1, keepdim=True).clamp(min=1.0)
        xf = c_ctx_flat.float()
        yf = y_ctx_asinh.float().unsqueeze(1).expand(B, C, T_ctx, 1).reshape(B * C, T_ctx, 1)
        rf = y_res_ctx.float().unsqueeze(1).expand(B, C, T_ctx, 1).reshape(B * C, T_ctx, 1)
        mx = (pf * xf).sum(dim=1, keepdim=True) / p_den
        my = (pf * yf).sum(dim=1, keepdim=True) / p_den
        mr = (pf * rf).sum(dim=1, keepdim=True) / p_den
        dx = (xf - mx) * pf
        dy = (yf - my) * pf
        dr = (rf - mr) * pf
        vx = (dx.pow(2).sum(dim=1, keepdim=True) + 1e-6).sqrt()
        vy = (dy.pow(2).sum(dim=1, keepdim=True) + 1e-6).sqrt()
        vr = (dr.pow(2).sum(dim=1, keepdim=True) + 1e-6).sqrt()
        corr_y = ((dx * dy).sum(dim=1, keepdim=True) / (vx * vy)).clamp(-1.0, 1.0)
        corr_r = ((dx * dr).sum(dim=1, keepdim=True) / (vx * vr)).clamp(-1.0, 1.0)
        obs_frac = (pf.sum(dim=1, keepdim=True) / max(1, T_ctx)).clamp(0.0, 1.0)
        corr_cue = self.corr_cue_proj(torch.cat([corr_y, corr_r, obs_frac], dim=-1).to(k_tok.dtype))

        t_step_flat = (
            t_step_ctx.unsqueeze(1).expand(B, C, T_ctx, 1).reshape(B * C, T_ctx, 1)
            if t_step_ctx is not None
            else None
        )
        protos = (self.val_enc(self.val_grid.to(k_tok.dtype)) + self.proto_offset.to(k_tok.dtype)).expand(
            B * C, -1, -1
        )
        if self.training and torch.is_grad_enabled() and (B * C * T_ctx > 16384):
            enc_out = torch.utils.checkpoint.checkpoint(
                self._xattn_encode, protos, k_tok, v_tok, pair_flat, c_ctx_flat, t_step_flat, use_reentrant=False
            )
        else:
            enc_out = self._xattn_encode(protos, k_tok, v_tok, pair_flat, c_ctx_flat, t_step_flat)
        z = protos + enc_out
        z = z + self.enc_ff(self.enc_ff_norm(z)) + corr_cue

        ch_valid = pair_obs.any(dim=2, keepdim=True).expand(B, C, self.M)
        z = self.proc_self(z)
        z = self.proc_ln(
            self.proc_var(z.view(B, C, self.M, D), target_only=False, kv_mask=ch_valid).reshape(B * C, self.M, D)
        )

        q_fut = self.val_enc(c_fut_flat) + self.temp_cov_proj(f_fut)
        h_fut = q_fut + self._xattn_decode(q_fut, z, x_fut=c_fut_flat)
        h_fut = (h_fut + self.dec_ff(self.dec_ff_norm(h_fut))).view(B, C, H, D)

        ch_has_ctx = pair_obs.any(dim=2, keepdim=True)
        eff_fut_obs = fut_obs & ch_has_ctx
        x_all = torch.cat([q_target.unsqueeze(1), h_fut], dim=1)
        tgt_ok = torch.ones((B, 1, H), dtype=torch.bool, device=q_target.device)
        var_mask = torch.cat([tgt_ok, eff_fut_obs], dim=1)

        x_all = self.fuse_var1(x_all, target_only=False, kv_mask=var_mask)
        x_all = x_all + self.fuse_ff1(self.fuse_ff1_norm(x_all))
        fused = self.fuse_var2(x_all, target_only=True, kv_mask=var_mask)[:, 0]
        fused = fused + self.fuse_ff2(self.fuse_ff2_norm(fused))
        return (1.0 + torch.tanh(self.film_gate(fused))) * q_target + fused


class SpecializedLatentPerceiverV332(nn.Module):
    """100% Pure-O(T) Specialized-Latent Perceiver V3.3.2 (ZERO `local_k`, ZERO fixed-size patches).

    Integrates all 3 pure-O(T) architectural levers diagnosed from V3.2:
      1. **Spectral Lock + Causal Multi-Scale EMA Level Anchors**: `GatedCausalGaborBankV33` gates
         its bounded refinement `gate * (c_raw + 0.5 * tanh(dc))` so inactive bins stay silent at
         `T = 8192`, while `CausalMultiScaleEMA` anchors recent level, slope, and volatility across
         `tau in [4 .. 4096]` steps.
      2. **Causal Periodic Phase-Folding Bank** (`CausalPhaseFoldingBank`): folds causally detrended
         history modulo top-K Gabor-detected periods onto circular von Mises phase prototypes,
         capturing sharp non-sinusoidal profiles (`168h` weekday/weekend, `P=96` solar, `P=7` retail).
      3. **Upgraded Value-Space Functional Branch** (`ValueSpaceFunctionalBranchV2`): adds multi-scale
         1D temporal covariate context (`dx_-1, dx_-6, dx_+1, ema6, ema24`), sharp Laplace value-distance
         kernel biases on encode & decode, locally centered and deseasonalized residual binding, channel
         correlation cues, and FiLM multiplicative/additive fusion.
    """

    def __init__(self, cfg: PerceiverIOConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        var_nhead = max(1, cfg.nhead // 2)

        self.m_low = max(4, cfg.num_latents // 3)
        self.m_mid = max(4, (cfg.num_latents - self.m_low) // 2)
        self.m_high = max(4, cfg.num_latents - self.m_low - self.m_mid)
        self.m_tot = self.m_low + self.m_mid + self.m_high
        self.m_func = self.m_low

        self.val_enc = ScalarValueEncoding(d)
        self.tgt_bind_enc = ScalarValueEncoding(d)
        self.wave_val_enc = ScalarValueEncoding(d)
        self.role_emb = nn.Parameter(torch.randn(3, d) * 0.2)
        self.missing_channel_emb = nn.Parameter(torch.randn(1, 1, d) * 0.05)

        # Group 1: Scale-balanced physical log-step recency + exact multi-scale causal EMA level anchors
        self.low_time_enc = BandFourierEncoding(d, min_cycles=0.25, max_cycles=4.0, num_bands=16, include_linear_t=True)
        self.trend_proj = nn.Linear(1, d, bias=False)
        nn.init.normal_(self.trend_proj.weight, std=0.05)
        self.low_latents = nn.Parameter(torch.randn(1, self.m_low, d) * 0.05)
        anchors = torch.linspace(-1.0, 0.0, self.m_low, dtype=torch.float32).view(1, self.m_low, 1)
        self.register_buffer("low_anchors", anchors, persistent=False)
        self.low_enc = PreNormCrossBlock(d, cfg.nhead, cfg.d_ff, dropout=cfg.dropout, use_temporal_bias=True)
        self.low_enc_ln = nn.LayerNorm(d)
        self.low_dec = PreNormCrossBlock(d, cfg.nhead, cfg.d_ff, dropout=cfg.dropout, use_temporal_bias=True)
        self.low_dec_ln = nn.LayerNorm(d)
        self.ema_anchor = CausalMultiScaleEMA(d)

        # Group 2: Strictly gated Constant-Q Gabor Banks + Causal Phase-Folding Bank
        self.mid_bank = GatedCausalGaborBankV33(
            d, num_latents=self.m_mid, min_period=36.0, max_period=2048.0, init_q_cycles=5.0
        )
        self.high_bank = GatedCausalGaborBankV33(
            d, num_latents=self.m_high, min_period=2.0, max_period=36.0, init_q_cycles=8.0
        )
        # Scale the kernel concentration with bin density to resolve shorter phase features.
        mid_bins = 168
        self.phase_bank = CausalPhaseFoldingBank(d, m_phi_mid=mid_bins, mid_kappa_scale=(mid_bins / 56) ** 2)

        # Joint 2D latent processor over [Low || Mid || High] across channels (O(1) in T)
        self.var_blocks = nn.ModuleList([
            VariableAttention2D(d, nhead=var_nhead, dropout=cfg.dropout)
            for _ in range(cfg.num_latent_layers)
        ])
        self.lat_blocks = nn.ModuleList([
            PreNormSelfBlock(d, cfg.nhead, cfg.d_ff, dropout=cfg.dropout)
            for _ in range(cfg.num_latent_layers)
        ])
        self.lat_ln = nn.LayerNorm(d)

        # Group 3: Value-Space Functional Branch V2
        d_ff_func = max(d, cfg.d_ff // 2)
        self.func_branch = ValueSpaceFunctionalBranchV2(
            d, cfg.nhead, d_ff_func, num_func_latents=self.m_func, dropout=cfg.dropout
        )

        self.out_ln = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, cfg.nb_quantiles),
        )
        self.start_quantile = cfg.start_quantile
        self.end_quantile = cfg.end_quantile
        self.nb_quantiles = cfg.nb_quantiles

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        target_coords: torch.Tensor,
        series_covar: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        undo_asinh_transform: bool = True,
        return_latent_only: bool = False,
    ) -> torch.Tensor:
        del coords_covar
        B, T_ctx, _ = series.shape
        T_q = target_coords.shape[1]
        D = self.cfg.d_model

        if mask is not None:
            mask = mask.bool().reshape(B, T_ctx)
            series = torch.where(mask.unsqueeze(-1), series, torch.zeros_like(series))
        else:
            missing = ~torch.isfinite(series[..., 0])
            if missing.any():
                mask = ~missing
                series = torch.where(mask.unsqueeze(-1), series, torch.zeros_like(series))

        y_asinh = torch.asinh(series)
        tgt_val = self.val_enc(y_asinh) + self.role_emb[0]
        if mask is not None:
            tgt_val = tgt_val * mask.unsqueeze(-1).to(tgt_val.dtype)

        t_step_ctx, t_step_fut, t_norm_ctx, t_norm_fut = compute_step_coords(coords, target_coords)
        psi_ctx = _log_step_coord(t_step_ctx)
        psi_fut = _log_step_coord(t_step_fut)
        low_c = self.low_anchors.to(psi_ctx.dtype).expand(B, -1, -1)
        low_t_ctx = self.low_time_enc(psi_ctx) + self.trend_proj(t_norm_ctx.to(tgt_val.dtype))

        ema_emb = self.ema_anchor(y_asinh, t_step_ctx, mask=mask)
        z_t_low = self.low_enc_ln(
            self.low_enc(
                (self.low_latents + self.role_emb[0].view(1, 1, -1)).expand(B, -1, -1).to(tgt_val.dtype),
                low_t_ctx + tgt_val,
                kv_mask=mask,
                q_coords=low_c,
                kv_coords=psi_ctx,
            )
            + ema_emb
        )
        z_t_mid, raw_mid = self.mid_bank.encode(tgt_val, t_step_ctx, mask=mask, y_scalar=y_asinh)
        z_t_high, raw_high = self.high_bank.encode(tgt_val, t_step_ctx, mask=mask, y_scalar=y_asinh)
        z_tgt = torch.cat([z_t_low, z_t_mid, z_t_high], dim=1)
        if mask is not None:
            empty_tgt = ~mask.any(dim=1)
            if empty_tgt.any():
                z_tgt = torch.where(empty_tgt.view(B, 1, 1), self.missing_channel_emb.to(z_tgt.dtype), z_tgt)

        has_cov = series_covar is not None and series_covar.shape[1] > 0
        cov_ctx_a: torch.Tensor | None = None
        cov_fut_a: torch.Tensor | None = None
        is_imputation = False

        if has_cov:
            assert series_covar is not None
            C, T_cov = series_covar.shape[1], series_covar.shape[2]
            cov_asinh = torch.asinh(series_covar)
            has_ctx_cov = (T_cov == T_ctx) or (T_cov == T_ctx + T_q)
            has_fut_cov = (T_cov == T_ctx + T_q) or (T_cov == T_q and T_q != T_ctx)

            if has_ctx_cov:
                cov_ctx_a = cov_asinh[:, :, :T_ctx]
                cov_ctx_obs = torch.isfinite(cov_ctx_a[..., 0])
                cov_ctx_safe = torch.where(cov_ctx_obs.unsqueeze(-1), cov_ctx_a, torch.zeros_like(cov_ctx_a))

                y_bind = self.tgt_bind_enc(y_asinh)
                if mask is not None:
                    y_bind = y_bind * mask.unsqueeze(-1).to(y_bind.dtype)
                cov_ctx_val = (
                    self.val_enc(cov_ctx_safe)
                    + y_bind.unsqueeze(1) * cov_ctx_obs.unsqueeze(-1).to(y_bind.dtype)
                    + self.role_emb[1]
                ).reshape(B * C, T_ctx, D)

                obs_flat = cov_ctx_obs.reshape(B * C, T_ctx)
                t_step_c = t_step_ctx.unsqueeze(1).expand(B, C, T_ctx, 1).reshape(B * C, T_ctx, 1)
                psi_c = psi_ctx.unsqueeze(1).expand(B, C, T_ctx, 1).reshape(B * C, T_ctx, 1)
                low_c_cov = low_c.unsqueeze(1).expand(B, C, self.m_low, 1).reshape(B * C, self.m_low, 1)
                low_t_cov = low_t_ctx.unsqueeze(1).expand(B, C, T_ctx, D).reshape(B * C, T_ctx, D)

                z_c_low = self.low_enc_ln(
                    self.low_enc(
                        (self.low_latents + self.role_emb[1].view(1, 1, -1))
                        .expand(B * C, -1, -1)
                        .to(cov_ctx_val.dtype),
                        low_t_cov + cov_ctx_val,
                        kv_mask=obs_flat,
                        q_coords=low_c_cov,
                        kv_coords=psi_c,
                    )
                )
                z_c_mid, _ = self.mid_bank.encode(cov_ctx_val, t_step_c, mask=obs_flat)
                z_c_high, _ = self.high_bank.encode(cov_ctx_val, t_step_c, mask=obs_flat)
                z_cov = torch.cat([z_c_low, z_c_mid, z_c_high], dim=1).view(B, C, self.m_tot, D)
                ch_valid = cov_ctx_obs.any(dim=2, keepdim=True).expand(B, C, self.m_tot)
                empty_ch = ~ch_valid
                if empty_ch.any():
                    z_cov = torch.where(
                        empty_ch.unsqueeze(-1), self.missing_channel_emb.to(z_cov.dtype).unsqueeze(1), z_cov
                    )
                Z = torch.cat([z_tgt.unsqueeze(1), z_cov], dim=1)
                lat_var_mask: torch.Tensor | None = torch.cat(
                    [torch.ones((B, 1, self.m_tot), dtype=torch.bool, device=series.device), ch_valid], dim=1
                )
            else:
                Z = z_tgt.unsqueeze(1)
                lat_var_mask = None

            if has_fut_cov:
                cov_fut_a = cov_asinh[:, :, -T_q:]
            elif has_ctx_cov and T_q == T_ctx and T_cov == T_ctx and torch.allclose(target_coords, coords, atol=1e-5):
                cov_fut_a = cov_ctx_a
                is_imputation = True
        else:
            Z = z_tgt.unsqueeze(1)
            lat_var_mask = None

        K = Z.shape[1]
        use_ckpt = self.training and torch.is_grad_enabled() and (B * K * self.m_tot > 4096)
        for va, lb in zip(self.var_blocks, self.lat_blocks):
            def _run_lat(x_in: torch.Tensor, _va=va, _lb=lb) -> torch.Tensor:
                x = _va(x_in, target_only=False, kv_mask=lat_var_mask) if K > 1 else x_in
                return _lb(x.reshape(B * K, self.m_tot, D)).view(B, K, self.m_tot, D)

            Z = torch.utils.checkpoint.checkpoint(_run_lat, Z, use_reentrant=False) if use_ckpt else _run_lat(Z)

        Z = self.lat_ln(Z)
        zt = Z[:, 0]
        if return_latent_only:
            return zt

        # Stage 3a: Balanced log-recency + strictly gated Gabor + Causal Phase-Folding synthesis
        low_t_fut = self.low_time_enc(psi_fut) + self.trend_proj(t_norm_fut.to(zt.dtype))
        q_low = self.low_dec_ln(
            self.low_dec(
                low_t_fut + self.role_emb[2],
                zt[:, : self.m_low],
                q_coords=psi_fut,
                kv_coords=low_c,
            )
            + ema_emb
        )
        q_mid, yw_mid = self.mid_bank.decode(zt[:, self.m_low : self.m_low + self.m_mid], raw_mid, t_step_fut)
        q_high, yw_high = self.high_bank.decode(zt[:, self.m_low + self.m_mid :], raw_high, t_step_fut)
        q = q_low + q_mid + q_high
        if yw_mid is not None and yw_high is not None:
            y_wave = (yw_mid + yw_high).clamp(-10.0, 10.0)
            q = q + self.wave_val_enc(y_wave.to(q.dtype))

        z_summary = zt.mean(dim=1)
        q_phase, _, y_phase_ctx = self.phase_bank(
            y_asinh,
            t_step_ctx,
            t_step_fut,
            mask,
            self.high_bank.omega,
            raw_high,
            self.mid_bank.omega,
            raw_mid,
            z_summary,
        )
        q = q + q_phase

        # Stage 3b: Value-Space Functional Branch V2 with deseasonalized residual binding
        if cov_ctx_a is not None and cov_fut_a is not None:
            # The temporal branch still sees the original level. Keep absolute
            # covariate values as keys so a response can depend on their level.
            y_bind = y_asinh - _causal_local_level(y_asinh, t_step_ctx, mask)
            y_res_ctx = (y_bind - y_phase_ctx.detach().to(y_asinh.dtype)).clamp(-10.0, 10.0)
            q = self.func_branch(
                q,
                y_bind,
                y_res_ctx,
                cov_ctx_a,
                cov_fut_a,
                tgt_mask=mask,
                t_step_ctx=t_step_ctx,
                is_imputation=is_imputation,
            )

        out = self.head(self.out_ln(q))
        if undo_asinh_transform:
            out = torch.sinh(out)
        return out


class PerceiverTSICLAdapter(nn.Module):
    """Adapt the TS-ICL concatenated query grid to the V3.3.2 model."""

    def __init__(self, model: SpecializedLatentPerceiverV332, eval_max_tokens: int = 160_000) -> None:
        super().__init__()
        self.model = model
        self.eval_max_tokens = eval_max_tokens

    def _forward_chunk(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        q_coords: torch.Tensor,
        series_covar: torch.Tensor | None,
        coords_covar: torch.Tensor | None,
        mask: torch.Tensor | None,
        return_latent_only: bool,
    ) -> torch.Tensor:
        use_bf16 = series.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=series.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            return self.model(
                series=series,
                coords=coords,
                target_coords=q_coords,
                series_covar=series_covar,
                coords_covar=coords_covar,
                mask=mask,
                undo_asinh_transform=False,
                return_latent_only=return_latent_only,
            )

    def forward(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        target_coords: torch.Tensor,
        series_covar: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        undo_asinh_transform: bool = True,
        return_latent_only: bool = False,
        grid_len: int | None = None,
        target_only: bool = True,
        **_kwargs,
    ) -> torch.Tensor:
        del grid_len, target_only
        B, t_ctx = series.shape[0], series.shape[1]
        # `TSICL._run_forward` passes concatenated `[coords_c, coords_t]` in `target_coords`
        q_coords = target_coords[:, t_ctx:] if target_coords.shape[1] > t_ctx else target_coords
        K = 1 + (series_covar.shape[1] if series_covar is not None else 0)
        tokens_per_sample = max(1, K * (t_ctx + q_coords.shape[1]))

        if not self.training and B > 1 and B * tokens_per_sample > self.eval_max_tokens:
            chunk_b = max(1, self.eval_max_tokens // tokens_per_sample)
            outs = []
            for s in range(0, B, chunk_b):
                e = min(B, s + chunk_b)
                outs.append(
                    self._forward_chunk(
                        series[s:e],
                        coords[s:e],
                        q_coords[s:e],
                        series_covar[s:e] if series_covar is not None else None,
                        coords_covar[s:e] if coords_covar is not None else None,
                        mask[s:e] if mask is not None else None,
                        return_latent_only=return_latent_only,
                    )
                )
            out = torch.cat(outs, dim=0)
        else:
            out = self._forward_chunk(
                series,
                coords,
                q_coords,
                series_covar,
                coords_covar,
                mask,
                return_latent_only=return_latent_only,
            )

        if return_latent_only:
            return out
        out = out.float()
        if undo_asinh_transform:
            out = torch.sinh(out.clamp(-10.0, 10.0))
        return out
