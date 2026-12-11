"""Time coordinates, trend estimates and periodic representations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .layers import ScalarValueEncoding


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
        freqs = torch.logspace(math.log10(min_cycles), math.log10(max_cycles), num_bands, dtype=torch.float32) * (
            2.0 * math.pi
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
        parts = (
            [c, torch.sin(angles), torch.cos(angles)]
            if self.include_linear_t
            else [torch.sin(angles), torch.cos(angles)]
        )
        feats = torch.cat(parts, dim=-1)
        return self.proj(feats.to(self.proj[0].weight.dtype))


def _log_step_coord(t_step: torch.Tensor) -> torch.Tensor:
    """Map elapsed steps to the fixed log scale used by the learned latent anchors."""
    scale = math.log1p(8192.0)
    return torch.sign(t_step) * (torch.log1p(t_step.abs()) / scale)


class GatedCausalGaborBank(nn.Module):
    """Encode and decode causal spectral features with a gated constant-Q Gabor bank."""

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
            365.0,
            336.0,
            168.0,
            96.0,
            84.0,
            56.0,
            52.0,
            48.0,
            42.0,
            33.6,
            32.0,
            30.0,
            28.0,
            24.0,
            21.0,
            16.0,
            14.0,
            12.0,
            8.0,
            7.0,
            6.0,
            4.8,
            4.0,
            3.5,
            2.3333,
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

    def forward(self, y_asinh: torch.Tensor, t_step: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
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
    prev_odd = F.pad(odd_state, (0, 0, 1, 0))[:, : even_update.shape[1]]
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
    """Recover repeating shapes that a single sinusoid cannot represent.

    Select dominant Gabor periods, remove the local trend, then average
    observations at similar phases of each cycle. A fixed number of periods
    and phase bins keeps the work linear in the number of timestamps.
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
        # Remove a local linear trend before averaging observations from different cycles.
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the query features and the fitted context seasonal component."""
        B, T_ctx, _ = y_asinh.shape
        T_q = t_step_fut.shape[1]
        if mask is not None:
            t_obs_min = (
                torch.where(mask, t_step_ctx.squeeze(-1).float(), torch.zeros_like(t_step_ctx.squeeze(-1).float()))
                .min(dim=1)
                .values
            )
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
            y_asinh,
            t_step_ctx,
            t_step_fut,
            mask,
            om_m,
            val_m,
            self.theta_mid,
            self.log_kappa_mid,
            self.log_q_mid,
            self.mid_kappa_scale,
        )
        # Recompute the dense phase kernels on large fine-grid training batches.
        if self.mid_kappa_scale > 1 and self.training and torch.is_grad_enabled() and B * T_ctx >= 4096:
            yc_m, yf_m, r2_m, cues_m = checkpoint(self._fold_bank, *mid_args, use_reentrant=False)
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
        return q_phase, y_phase_ctx
