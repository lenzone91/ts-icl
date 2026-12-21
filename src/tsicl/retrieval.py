"""Attention heads and closed-form innovation ridge over observed history."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers import safe_key_mask


def _history_age(context: torch.Tensor) -> torch.Tensor:
    """Log-compressed age `log1p(|t_k|)` for history timestamps `t_k <= 0`, preserving stride-0."""
    batch = context.size(0)
    uniform = batch > 1 and context.stride(0) == 0
    ctx_u = context[:1, :, 0] if uniform else context[..., 0]
    age = torch.log1p((-ctx_u.float()).clamp_min(0.0))
    return age.expand(batch, -1) if uniform else age


class _TargetRead(nn.Module):
    def __init__(self, d: int, d_in: int | None = None) -> None:
        super().__init__()
        d_in = d if d_in is None else d_in
        self.out = nn.Linear(16, d, bias=False)
        self.value = nn.Linear(d_in, 16)

    def _read(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        v = self.value(target)
        z = F.scaled_dot_product_attention(
            query.to(v)[:, None],
            key.to(v)[:, None],
            v[:, None],
            attn_mask=safe_key_mask(mask)[:, None, None],
            scale=scale,
        )
        return self.out(z[:, 0])


class CovariateRetrieval(_TargetRead):
    """Per-channel identity-preserving, usable-only covariate retrieval with recency decay."""

    def __init__(self, d: int, d_in: int | None = None) -> None:
        super().__init__(d, d_in)
        d_in = d if d_in is None else d_in
        # Bias-free per-channel key projection keeps unobserved entries strictly zero.
        self.key = nn.Linear(d_in, 16, bias=False)
        self.channel_gate = nn.Linear(d, 1)
        nn.init.zeros_(self.channel_gate.weight)
        nn.init.zeros_(self.channel_gate.bias)
        self.q_ctrl = nn.Linear(d, 2)
        nn.init.zeros_(self.q_ctrl.weight)
        with torch.no_grad():
            self.q_ctrl.bias.copy_(torch.tensor([0.0, -2.0]))

    def query_key(
        self,
        q: torch.Tensor,
        cov_raw: torch.Tensor,
        observed: torch.Tensor,
        context: torch.Tensor,
        length: int,
        cov_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build per-channel query/key tensors `(B, H, C*16+1)` and `(B, T, C*16+1)`."""
        b, c, total, _ = cov_raw.shape
        horizon = q.size(1)
        dtype = cov_raw.dtype
        obs_past = observed[:, :, :length]
        obs_fut = observed[:, :, length:]
        # Usable-only (Prop. 1): past-only and future-only channels never dilute matching.
        usable = obs_past.any(dim=-1) & obs_fut.any(dim=-1)  # (B, C)
        if cov_latents is not None:
            w_c = F.softplus(self.channel_gate(cov_latents).squeeze(-1).float())
        else:
            w_c = torch.ones((b, c), device=cov_raw.device, dtype=torch.float32)
        w_c = w_c * usable.float()

        obs_fut_u = obs_fut & usable[:, :, None]  # (B, C, H)
        has_fut_step = obs_fut_u.any(dim=1)  # (B, H)
        active_w = (obs_fut_u.float() * w_c[:, :, None]).sum(dim=1).clamp_min(1e-6)  # (B, H)

        k_all = self.key(cov_raw) * observed.to(dtype).unsqueeze(-1)  # (B, C, total, 16)
        k_past = k_all[:, :, :length]
        k_fut = k_all[:, :, length:]

        ctrl = self.q_ctrl(q).float()
        has_f = has_fut_step.float()
        temp = F.softplus(ctrl[..., 0]) * has_f
        decay = F.softplus(ctrl[..., 1]) * has_f

        scale_ch = (w_c / math.sqrt(16.0))[:, :, None] * (temp / active_w)[:, None, :]  # (B, C, H)
        q_ch = (
            (k_fut.float() * scale_ch.unsqueeze(-1))
            .permute(0, 2, 1, 3)
            .reshape(b, horizon, c * 16)
        )
        k_ch = k_past.float().permute(0, 2, 1, 3).reshape(b, length, c * 16)
        age = _history_age(context)
        query = torch.cat((q_ch, decay.unsqueeze(-1)), dim=-1).to(dtype)
        key = torch.cat((k_ch, -age.unsqueeze(-1)), dim=-1).to(dtype)
        return query, key

    def _univariate_mean(
        self, target: torch.Tensor, mask: torch.Tensor, horizon: int
    ) -> torch.Tensor:
        """Exact O(1) limit when no usable future covariate exists: uniform masked mean."""
        m = mask.to(target.dtype)
        mean_t = (target * m.unsqueeze(-1)).sum(dim=1, keepdim=True) / m.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0).unsqueeze(-1)
        return self.out(self.value(mean_t)).expand(-1, horizon, -1)

    def forward(
        self,
        q: torch.Tensor,
        target: torch.Tensor,
        cov: torch.Tensor,
        observed: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor,
        cov_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        length = target.size(1)
        if cov.size(1) == 0 or cov.size(2) <= length:
            return self._univariate_mean(target, mask, q.size(1))
        query, key = self.query_key(q, cov, observed, context, length, cov_latents)
        return self._read(query, key, target, mask, scale=1.0)


class PeriodicRetrieval(_TargetRead):
    """Series-conditioned periodic phase retrieval with expanded calendar bank and recency decay."""

    def __init__(self, d: int, d_in: int | None = None) -> None:
        super().__init__(d, d_in)
        periods = torch.tensor(
            [
                2.0,
                4.0,
                5.0,
                7.0,
                12.0,
                14.0,
                24.0,
                48.0,
                52.0,
                60.0,
                96.0,
                144.0,
                168.0,
                288.0,
                365.0,
                672.0,
            ]
        )
        self.register_buffer("omega", 2 * torch.pi / periods)
        self.weight = nn.Parameter(torch.zeros_like(periods))
        self.ctrl = nn.Linear(d, len(periods) + 1)
        nn.init.zeros_(self.ctrl.weight)
        with torch.no_grad():
            self.ctrl.bias.zero_()
            self.ctrl.bias[-1] = -2.0

    def query_key(
        self,
        q: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = context.size(0)
        n_p = self.omega.numel()
        uniform = batch > 1 and context.stride(0) == 0 and queries.stride(0) == 0
        ctx_u = context[:1] if uniform else context
        qry_u = queries[:1] if uniform else queries
        phase = torch.cat((ctx_u, qry_u), dim=1).float() * self.omega
        features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        k_phase, q_phase = features.split((context.size(1), queries.size(1)), dim=1)
        if uniform:
            k_phase = k_phase.expand(batch, -1, -1)
            q_phase = q_phase.expand(batch, -1, -1)

        ctrl = self.ctrl(q).float()
        w_p = F.softplus(ctrl[..., :n_p] + self.weight.float()) * (4.0 / math.sqrt(2.0 * n_p))
        decay = F.softplus(ctrl[..., n_p:])
        q_scaled = q_phase * w_p.repeat(1, 1, 2)
        age = _history_age(context)
        query = torch.cat((q_scaled, decay), dim=-1)
        key = torch.cat((k_phase, -age.unsqueeze(-1)), dim=-1)
        return query, key

    def forward(
        self,
        q: torch.Tensor,
        target: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        query, key = self.query_key(q, context, queries)
        return self._read(query, key, target, mask, scale=1.0)


def fused_target_read(
    retrieve: CovariateRetrieval,
    periodic_read: PeriodicRetrieval,
    q: torch.Tensor,
    target: torch.Tensor,
    cov_raw: torch.Tensor,
    cov_observed: torch.Tensor,
    context: torch.Tensor,
    queries: torch.Tensor,
    mask: torch.Tensor,
    cov_latents: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute `retrieve(...) + periodic_read(...)` sharing value/output projections."""
    length = target.size(1)
    if cov_raw.size(1) == 0 or cov_raw.size(2) <= length:
        return retrieve._univariate_mean(target, mask, q.size(1)) + periodic_read(
            q, target, context, queries, mask
        )

    q_cov, k_cov = retrieve.query_key(q, cov_raw, cov_observed, context, length, cov_latents)
    q_per, k_per = periodic_read.query_key(q, context, queries)

    w_v = torch.cat((retrieve.value.weight, periodic_read.value.weight), dim=0)
    b_v = torch.cat((retrieve.value.bias, periodic_read.value.bias), dim=0)
    v_cov, v_per = F.linear(target, w_v, b_v).chunk(2, dim=-1)
    attn_mask = safe_key_mask(mask)[:, None, None]
    z_cov = F.scaled_dot_product_attention(
        q_cov.to(v_cov)[:, None],
        k_cov.to(v_cov)[:, None],
        v_cov[:, None],
        attn_mask=attn_mask,
        scale=1.0,
    )[:, 0]
    z_per = F.scaled_dot_product_attention(
        q_per.to(v_per)[:, None],
        k_per.to(v_per)[:, None],
        v_per[:, None],
        attn_mask=attn_mask,
        scale=1.0,
    )[:, 0]
    w_o = torch.cat((retrieve.out.weight, periodic_read.out.weight), dim=1)
    return F.linear(torch.cat((z_cov, z_per), dim=-1), w_o)


def _solve_spd(gram: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve batched strictly-SPD ridge systems `(N, P, P) X = (N, P, M)` without error sync."""
    p = gram.size(-1)
    if p == 1:
        return rhs / gram
    if p == 2:
        a = gram[:, 0:1, 0:1]
        b12 = gram[:, 0:1, 1:2]
        d = gram[:, 1:2, 1:2]
        det = (a * d - b12 * b12).clamp_min(1e-12)
        r0 = rhs[:, 0:1, :]
        r1 = rhs[:, 1:2, :]
        return torch.cat(
            ((d * r0 - b12 * r1) / det, (a * r1 - b12 * r0) / det), dim=1
        )
    return torch.linalg.solve_ex(gram, rhs, check_errors=False)[0]


class FourierInnovationRidge(nn.Module):
    """Multi-scale closed-form nonlinear + lagged ridge on calendar-harmonic innovations."""

    def __init__(
        self,
        d_model: int,
        *,
        windows: tuple[int, ...] = (32, 256, 2048),
        harmonic_lambda: float = 0.05,
        ridge_lambda: float = 0.1,
    ) -> None:
        super().__init__()
        if not windows or any(int(w) < 1 for w in windows):
            raise ValueError(
                "windows must be a non-empty sequence of positive integers."
            )
        periods = torch.tensor(
            [
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                12.0,
                14.0,
                24.0,
                48.0,
                56.0,
                60.0,
                84.0,
                96.0,
                144.0,
                168.0,
                288.0,
                336.0,
                365.0,
                672.0,
            ]
        )
        self.register_buffer("periods", periods, persistent=False)
        self.register_buffer("omega", 2.0 * math.pi / periods)
        # Basis: [1, linear_trend, cos(omega*t), sin(omega*t)].
        reg = torch.full((2 * len(periods) + 2,), harmonic_lambda, dtype=torch.float32)
        reg[0] = 1e-4
        reg[1] = 1e-3
        self.register_buffer("harmonic_reg", reg, persistent=False)
        self.windows = tuple(int(w) for w in windows)
        self.harmonic_lambda = harmonic_lambda
        self.ridge_lambda = ridge_lambda

        n_scales = len(self.windows)
        pair_i = [i for i in range(n_scales) for j in range(i + 1, n_scales)]
        pair_j = [j for i in range(n_scales) for j in range(i + 1, n_scales)]
        self.register_buffer("_pair_i", torch.tensor(pair_i, dtype=torch.long), persistent=False)
        self.register_buffer("_pair_j", torch.tensor(pair_j, dtype=torch.long), persistent=False)
        self._plan_cache: dict[tuple[int, torch.device], tuple] = {}
        # Per scale: (delta, r2, resid_std, oos_r2, log_lev, log_ny).
        # Per pair: (|delta_i - delta_j|, 1 - cos(beta_i, beta_j)).
        # Global: has_fut.
        self.num_features = 6 * n_scales + 2 * len(pair_i) + 1
        # Bias-free MLP masked by future observation keeps NaN-padded futures
        # strictly identical to past-only inputs (0 -> 0).
        hidden = 64
        self.proj = nn.Sequential(
            nn.Linear(self.num_features, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, d_model, bias=False),
        )
        nn.init.normal_(self.proj[-1].weight, std=0.01)

    def _build_harmonic_basis(
        self, th: torch.Tensor, tf: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Build adaptive `[1, linear_trend, active_cos, active_sin]` basis masked by history span."""
        b, w = th.shape
        uniform_t = b == 1 or (th.stride(0) == 0 and tf.stride(0) == 0)
        th_u = th[:1] if uniform_t else th
        tf_u = tf[:1] if uniform_t else tf
        t_all = torch.cat((th_u, tf_u), dim=1)  # (bt, W + H)

        t_min = th_u.amin(dim=1, keepdim=True)
        t_max = th_u.amax(dim=1, keepdim=True)
        hist_span = (t_max - t_min).clamp_min(1.0)
        t_mid = 0.5 * (t_min + t_max)
        # Only activate the linear trend term once enough span exists to avoid small-n blowup.
        trend_active = (hist_span >= 11.0).float()
        t_lin = ((t_all - t_mid) / (0.5 * hist_span)) * trend_active  # (bt, W + H)

        # Mask out periods longer than 0.75 * hist_span so short contexts never overfit/extrapolate long cycles.
        active_p = (self.periods.float().view(1, 1, -1) <= 0.75 * hist_span[..., None]).float()
        ang = t_all[..., None] * self.omega.float()
        phi = torch.cat(
            (
                torch.ones_like(t_all[..., None]),
                t_lin[..., None],
                ang.cos() * active_p,
                ang.sin() * active_p,
            ),
            dim=-1,
        )
        return phi[:, :w], phi[:, w:], uniform_t

    def _solve_harmonic_theta(
        self,
        gram_sum: torch.Tensor,
        rhs_sum: torch.Tensor,
        n_obs: torch.Tensor,
    ) -> torch.Tensor:
        """Solve batched `(gram_sum / n_obs + reg) theta = rhs_sum / n_obs` via Cholesky."""
        b, k, d, _ = gram_sum.shape
        reg = self.harmonic_reg.to(device=gram_sum.device, dtype=torch.float32)
        n_c = n_obs.clamp_min(1.0)
        gram = gram_sum / n_c[..., None]
        gram.diagonal(dim1=-2, dim2=-1).add_(reg)
        rhs = (rhs_sum / n_c).reshape(b * k, d, 1)
        chol = torch.linalg.cholesky_ex(gram.reshape(b * k, d, d), check_errors=False)[0]
        return torch.cholesky_solve(rhs, chol).squeeze(-1).view(b, k, d)

    def _harmonic_baselines(
        self,
        xh: torch.Tensor,
        oh: torch.Tensor,
        th: torch.Tensor,
        tf: torch.Tensor,
        *,
        need_fut_target: bool = True,
        return_gram: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]]
    ):
        b, k, w = xh.shape
        h = tf.size(1)
        phi_h, phi_f, uniform_t = self._build_harmonic_basis(th, tf)
        d = phi_h.size(-1)
        reg = self.harmonic_reg.to(device=xh.device, dtype=torch.float32)

        oh_f = oh.float()
        xv = xh * oh_f
        n_obs = oh_f.sum(dim=2, keepdim=True)  # (B, K, 1)
        if uniform_t:
            rhs_sum = (xv.reshape(b * k, w) @ phi_h[0]).view(b, k, d)
        else:
            rhs_sum = torch.bmm(xv, phi_h)

        theta_all = torch.empty((b, k, d), device=xh.device, dtype=torch.float32)
        gram_sum_all = (
            torch.empty((b, k, d, d), device=xh.device, dtype=torch.float32)
            if return_gram
            else None
        )
        ph_exp = phi_h.expand(b, w, d)
        # Solve channel-wise SPD harmonic ridge via Cholesky in bounded chunks.
        chunk = max(1, 64 // max(k, 1))
        for start in range(0, b, chunk):
            stop = min(b, start + chunk)
            bs = stop - start
            bk = bs * k
            ph = ph_exp[start:stop, None].expand(bs, k, w, d).reshape(bk, w, d)
            ow = oh_f[start:stop].reshape(bk, w)
            no = n_obs[start:stop].clamp_min(1.0).reshape(bk, 1, 1)
            gram_s = torch.bmm((ph * ow[..., None]).transpose(1, 2), ph)
            if gram_sum_all is not None:
                gram_sum_all[start:stop] = gram_s.view(bs, k, d, d)
            gram = gram_s / no
            gram.diagonal(dim1=-2, dim2=-1).add_(reg)
            chol = torch.linalg.cholesky_ex(gram, check_errors=False)[0]
            rhs = (rhs_sum[start:stop] / n_obs[start:stop].clamp_min(1.0)).reshape(bk, d, 1)
            theta_all[start:stop] = (
                torch.cholesky_solve(rhs, chol).squeeze(-1).view(bs, k, d)
            )

        theta_f = theta_all if need_fut_target else theta_all[:, 1:]
        k_f = theta_f.size(1)
        if uniform_t:
            base_h = (theta_all.reshape(b * k, d) @ phi_h[0].T).view(b, k, w)
            base_f = (theta_f.reshape(b * k_f, d) @ phi_f[0].T).view(b, k_f, h)
        else:
            base_h = torch.bmm(theta_all, phi_h.transpose(1, 2))
            base_f = torch.bmm(theta_f, phi_f.transpose(1, 2))
        if return_gram:
            assert gram_sum_all is not None
            return base_h, base_f, (phi_h, gram_sum_all, rhs_sum, n_obs, uniform_t)
        return base_h, base_f

    @staticmethod
    def _expand_features(
        dh_x: torch.Tensor,
        oh_x: torch.Tensor,
        df_x: torch.Tensor,
        of_x: torch.Tensor,
        th: torch.Tensor,
        tf: torch.Tensor,
        usable_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expand each usable covariate into `(x[t], |x[t]|, x[t-1], x[t-2])` with query-permutation invariance."""
        b, w, c = dh_x.shape
        h = df_x.size(1)
        uc = usable_c[:, None, :]  # (B, 1, C)
        oh_u = oh_x & uc
        of_u = of_x & uc
        dh_u = dh_x * oh_u.float()
        df_u = df_x * of_u.float()

        # Sort future queries chronologically so lag-1/lag-2 are invariant to query permutation.
        order = tf.argsort(dim=1, stable=True)
        inv_order = order.argsort(dim=1)
        order_c = order.unsqueeze(-1).expand(-1, -1, c)
        inv_c = inv_order.unsqueeze(-1).expand(-1, -1, c)

        tf_s = tf.gather(1, order)
        df_s = df_u.gather(1, order_c)
        of_s = of_u.gather(1, order_c)

        x_seq = torch.cat((dh_u, df_s), dim=1)  # (B, W + H, C)
        o_seq = torch.cat((oh_u, of_s), dim=1)
        t_seq = torch.cat((th, tf_s), dim=1)  # (B, W + H)
        total = w + h
        # Only cross the history->future boundary for genuinely future queries (t_q > t_hist_max).
        t_hist_end = th[:, -1:]
        is_future = torch.arange(total, device=dh_x.device).view(1, -1) >= w

        def causal_lag(lag: int) -> tuple[torch.Tensor, torch.Tensor]:
            if total <= lag:
                z = torch.zeros_like(x_seq)
                return z, torch.zeros_like(o_seq)
            dt = t_seq[:, lag:] - t_seq[:, :-lag]
            # Valid lag: strictly positive gap within 2.5*lag steps; never bridge past interleaved queries.
            step_ok = (dt > 0.0) & (dt <= 2.5 * lag)
            fut_ok = (~is_future[:, lag:]) | (t_seq[:, lag:] > t_hist_end)
            ok = F.pad(step_ok & fut_ok, (lag, 0), value=False)
            x_l = F.pad(x_seq[:, :-lag], (0, 0, lag, 0))
            o_l = F.pad(o_seq[:, :-lag], (0, 0, lag, 0), value=False) & ok.unsqueeze(-1)
            return x_l * o_l.float(), o_l

        x_l1, o_l1 = causal_lag(1)
        x_l2, o_l2 = causal_lag(2)

        def unsort_fut(seq_x: torch.Tensor, seq_o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                seq_x[:, :w],
                seq_o[:, :w],
                seq_x[:, w:].gather(1, inv_c),
                seq_o[:, w:].gather(1, inv_c),
            )

        xh1, oh1, xf1, of1 = unsort_fut(x_l1, o_l1)
        xh2, oh2, xf2, of2 = unsort_fut(x_l2, o_l2)

        # Pack 4 features per covariate: [x, |x|, lag1, lag2] -> (B, W/H, 4*C).
        xh_exp = torch.stack((dh_u, dh_u.abs(), xh1, xh2), dim=-1).reshape(b, w, 4 * c)
        oh_exp = torch.stack((oh_u, oh_u, oh1, oh2), dim=-1).reshape(b, w, 4 * c)
        xf_exp = torch.stack((df_u, df_u.abs(), xf1, xf2), dim=-1).reshape(b, h, 4 * c)
        of_exp = torch.stack((of_u, of_u, of1, of2), dim=-1).reshape(b, h, 4 * c)
        return xh_exp, oh_exp, xf_exp, of_exp

    @staticmethod
    def _slice_stats_flat(
        y_s: torch.Tensor,
        wy_s: torch.Tensor,
        x_s: torch.Tensor,
        wx_s: torch.Tensor,
    ) -> torch.Tensor:
        """Pack exact additive sufficient statistics of one slice into `(B, 3 + 2P + 3P^2)`.

        Because `wx_s` is binary `{0, 1}`, `n_x = diag(W_x^T W_x)` and `s_x = diag(W_x^T X)`
        follow directly from the single Gram matmul without extra reductions.
        """
        b, _, p_dim = x_s.shape
        pp = p_dim * p_dim
        a_mat = torch.cat((x_s, wx_s), dim=-1)
        b_mat = torch.cat((x_s, wx_s, y_s.unsqueeze(-1)), dim=-1)
        p = torch.bmm(a_mat.transpose(1, 2), b_mat)  # (B, 2P, 2P + 1)
        return torch.cat(
            (
                wy_s.sum(dim=1, keepdim=True),
                y_s.sum(dim=1, keepdim=True),
                y_s.square().sum(dim=1, keepdim=True),
                p[:, :p_dim, 2 * p_dim],  # s_xy
                p[:, p_dim:, 2 * p_dim],  # s_wy
                p[:, :p_dim, :p_dim].reshape(b, pp),  # s_xx
                p[:, p_dim:, :p_dim].reshape(b, pp),  # s_wx
                p[:, p_dim:, p_dim : 2 * p_dim].reshape(b, pp),  # s_ww
            ),
            dim=-1,
        )

    def _unpack_systems(
        self,
        flat: torch.Tensor,
        p_dim: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Reconstruct batched centered scale-normalized ridge `(gram, rhs, dy_mean, dx_mean, var_y, has_hist, n_y, reg_diag)`."""
        pp = p_dim * p_dim
        n_y = flat[:, 0:1]
        s_y = flat[:, 1:2]
        s_yy = flat[:, 2:3]
        s_xy = flat[:, 3 : 3 + p_dim]
        s_wy = flat[:, 3 + p_dim : 3 + 2 * p_dim]
        off = 3 + 2 * p_dim
        s_xx = flat[:, off : off + pp].view(-1, p_dim, p_dim)
        s_wx = flat[:, off + pp : off + 2 * pp].view(-1, p_dim, p_dim)
        s_ww = flat[:, off + 2 * pp : off + 3 * pp].view(-1, p_dim, p_dim)

        n_x = s_ww.diagonal(dim1=-2, dim2=-1)
        s_x = s_wx.diagonal(dim1=-2, dim2=-1)
        denom = n_y.clamp_min(1.0)
        dy_mean = s_y / denom
        var_y = (s_yy / denom - dy_mean.square()).clamp_min(0.0)
        dx_mean = s_x / n_x.clamp_min(1.0)

        rhs = ((s_xy - dx_mean * s_wy) / denom).unsqueeze(-1)
        xm_i = dx_mean.unsqueeze(-1)
        xm_j = dx_mean.unsqueeze(-2)
        gram = (
            s_xx - xm_i * s_wx - xm_j * s_wx.transpose(1, 2) + (xm_i * xm_j) * s_ww
        ) / denom.unsqueeze(-1)
        # Scale-normalized diagonal ridge prevents over-shrinking low-variance seasonal/rare innovations.
        diag_g = gram.diagonal(dim1=-2, dim2=-1)
        reg_diag = self.ridge_lambda * diag_g.clamp_min(1e-3)
        diag_g.add_(reg_diag)
        return gram, rhs, dy_mean, dx_mean, var_y, n_x > 0, n_y, reg_diag

    @staticmethod
    def _eval_oos(
        dh_y_val: torch.Tensor,
        dh_x_val: torch.Tensor,
        wy_val: torch.Tensor,
        wx_val: torch.Tensor,
        tr_count: torch.Tensor,
        dy_mean_tr: torch.Tensor,
        dx_mean_tr: torch.Tensor,
        usable_tr: torch.Tensor,
        beta_tr: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate OOS R^2 for one or more windows sharing the same validation tail."""
        val_count = wy_val.sum(dim=1, keepdim=True)
        val_denom = val_count.clamp_min(1.0)
        dy_val = (dh_y_val - dy_mean_tr) * wy_val
        dx_val = (dh_x_val - dx_mean_tr.unsqueeze(1)) * (
            wx_val * usable_tr[:, None, :].float()
        )
        dy_val_hat = torch.bmm(dx_val, beta_tr.unsqueeze(-1)).squeeze(-1) * wy_val
        mse_base = dy_val.square().sum(dim=1, keepdim=True) / val_denom
        mse_pred = ((dy_val - dy_val_hat) * wy_val).square().sum(
            dim=1, keepdim=True
        ) / val_denom
        valid_oos = (tr_count >= 2.0) & (val_count >= 2.0) & (mse_base > 1e-6)
        raw_oos = (1.0 - mse_pred / mse_base.clamp_min(1e-6)).clamp(-1.0, 1.0)
        return torch.where(valid_oos, raw_oos, torch.zeros_like(raw_oos))

    def _scale_summary(
        self,
        dh_w: torch.Tensor,
        oh_w: torch.Tensor,
        df_cov: torch.Tensor,
        of: torch.Tensor,
        has_fut_any: torch.Tensor,
        eye: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(delta, r2, resid_std, oos_r2, beta)` for a single history window."""
        del eye
        b, _, w = dh_w.shape
        c = dh_w.size(1) - 1
        y_obs = oh_w[:, 0]
        x_obs = oh_w[:, 1:].transpose(1, 2) & has_fut_any[:, None, :]
        wy = y_obs.float()
        wx = (y_obs[..., None] & x_obs).float()
        dy = dh_w[:, 0] * wy
        dx = dh_w[:, 1:].transpose(1, 2) * wx

        full_flat = self._slice_stats_flat(dy, wy, dx, wx)
        if w >= 8:
            val_len = max(2, min(w // 4, 64))
            tr_len = w - val_len
            tr_flat = self._slice_stats_flat(
                dy[:, :tr_len], wy[:, :tr_len], dx[:, :tr_len], wx[:, :tr_len]
            )
            flat = torch.cat((full_flat, tr_flat), dim=0)
        else:
            val_len, tr_len = 0, w
            flat = full_flat

        gram, rhs, dy_mean, dx_mean, var_y, has_hist, n_y, reg_diag = self._unpack_systems(
            flat, c
        )
        usable_all = has_hist & has_fut_any.repeat(flat.size(0) // b, 1)
        betas = _solve_spd(gram, rhs).squeeze(-1) * usable_all.float()

        beta = betas[:b]
        usable = usable_all[:b]
        rhs_f = rhs[:b].squeeze(-1)
        vy_f = var_y[:b]
        ny_f = n_y[:b]
        reg_f = reg_diag[:b]
        var_res = (
            vy_f
            - (beta * rhs_f).sum(dim=-1, keepdim=True)
            - (reg_f * beta.square()).sum(dim=-1, keepdim=True)
        ).clamp_min(0.0)
        valid_r2 = (ny_f >= 2.0) & (vy_f > 1e-6)
        r2 = torch.where(
            valid_r2,
            (1.0 - var_res / vy_f.clamp_min(1e-6)).clamp(0.0, 1.0),
            torch.zeros_like(vy_f),
        )
        resid_std = torch.where(
            valid_r2, var_res.sqrt().clamp_max(5.0), torch.zeros_like(vy_f)
        )

        if val_len > 0:
            oos_r2 = self._eval_oos(
                dh_w[:, 0, tr_len:],
                dh_w[:, 1:, tr_len:].transpose(1, 2),
                wy[:, tr_len:],
                wx[:, tr_len:],
                n_y[b:],
                dy_mean[b:],
                dx_mean[b:],
                usable & usable_all[b:],
                betas[b:],
            )
        else:
            oos_r2 = torch.zeros_like(r2)

        fut_mask = (of.transpose(1, 2) & usable[:, None]).float()
        dxf_c = (df_cov.transpose(1, 2) - dx_mean[:b].unsqueeze(1)) * fut_mask
        delta = torch.bmm(dxf_c, beta.unsqueeze(-1)).clamp(-10.0, 10.0)
        return delta, r2, resid_std, oos_r2, beta

    def _window_plan(self, w_max: int, device: torch.device) -> tuple:
        """Cache static slice cutpoints, indicator matrix, and index tensors per `(w_max, device)`."""
        key = (w_max, device)
        cached = self._plan_cache.get(key)
        if cached is not None:
            return cached

        eff_wins = [min(w_max, win) for win in self.windows]
        unique_wins = list(dict.fromkeys(eff_wins))
        n_u = len(unique_wins)
        win_to_u = {w: idx for idx, w in enumerate(unique_wins)}

        cuts = {0}
        val_lens: list[int] = []
        for w in unique_wins:
            cuts.add(w)
            vl = max(2, min(w // 4, 64)) if w >= 8 else 0
            val_lens.append(vl)
            if vl > 0:
                cuts.add(vl)
        sorted_cuts = sorted(cuts)
        cut_to_idx = {cut: idx for idx, cut in enumerate(sorted_cuts)}
        n_slices = len(sorted_cuts) - 1

        ind_rows: list[list[float]] = []
        for w in unique_wins:
            hi_i = cut_to_idx[w]
            ind_rows.append([1.0 if s < hi_i else 0.0 for s in range(n_slices)])
        by_vl_raw: dict[int, list[tuple[int, int]]] = {}
        for u_idx, (w, vl) in enumerate(zip(unique_wins, val_lens)):
            if vl > 0:
                lo_i, hi_i = cut_to_idx[vl], cut_to_idx[w]
                sys_idx = len(ind_rows)
                by_vl_raw.setdefault(vl, []).append((u_idx, sys_idx))
                ind_rows.append(
                    [1.0 if lo_i <= s < hi_i else 0.0 for s in range(n_slices)]
                )

        ind = torch.tensor(ind_rows, device=device, dtype=torch.float32)
        vl_groups = [
            (
                vl,
                torch.tensor([u for u, _ in entries], device=device, dtype=torch.long),
                torch.tensor([s for _, s in entries], device=device, dtype=torch.long),
            )
            for vl, entries in by_vl_raw.items()
        ]
        identity_scales = n_u == len(eff_wins)
        scale_idx = (
            None
            if identity_scales
            else torch.tensor([win_to_u[w] for w in eff_wins], device=device, dtype=torch.long)
        )
        pair_i_list = self._pair_i.tolist()
        pair_j_list = self._pair_j.tolist()
        distinct = (
            torch.tensor(
                [eff_wins[i] != eff_wins[j] for i, j in zip(pair_i_list, pair_j_list)],
                device=device,
                dtype=torch.bool,
            ).view(-1, 1, 1)
            if pair_i_list
            else None
        )
        plan = (sorted_cuts, n_u, ind, vl_groups, scale_idx, distinct)
        if len(self._plan_cache) >= 64:
            self._plan_cache.clear()
        self._plan_cache[key] = plan
        return plan

    def forward(
        self,
        x: torch.Tensor,
        observed: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
    ) -> torch.Tensor | None:
        t_len = context.size(1)
        if x.size(1) <= 1 or x.size(2) <= t_len:
            return None
        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=x.device.type, enabled=False),
        ):
            b, k, _, _ = x.shape
            c = k - 1
            p_dim = 4 * c
            h = queries.size(1)
            w_max = min(t_len, max(self.windows))
            th = context[:, -w_max:, 0].float()
            tf = queries[..., 0].float()
            xh = x[:, :, t_len - w_max : t_len, 0].float()
            oh = observed[:, :, t_len - w_max : t_len]
            xf = x[:, 1:, t_len:, 0].float()
            of = observed[:, 1:, t_len:]

            base_h, base_f_cov, (phi_h, gram_h_full, rhs_h_full, n_h_full, uniform_t) = (
                self._harmonic_baselines(
                    xh, oh, th, tf, need_fut_target=False, return_gram=True
                )
            )
            dh = xh - base_h
            df_cov_t = (xf - base_f_cov).transpose(1, 2)  # (B, H, C)
            of_t = of.transpose(1, 2)  # (B, H, C)

            has_fut_any = of.any(dim=-1)  # (B, C)
            dh_x_exp, oh_x_exp, df_x_exp, of_x_exp = self._expand_features(
                dh[:, 1:].transpose(1, 2),
                oh[:, 1:].transpose(1, 2),
                df_cov_t,
                of_t,
                th,
                tf,
                has_fut_any,
            )
            has_fut_p = of_x_exp.any(dim=1)  # (B, P)
            global_usable = oh_x_exp.any(dim=1) & has_fut_p
            has_fut = (of_x_exp & global_usable[:, None, :]).any(dim=-1, keepdim=True)

            sorted_cuts, n_u, ind, vl_groups, scale_idx, distinct = self._window_plan(
                w_max, x.device
            )

            y_obs_all = oh[:, 0]
            wy_all = y_obs_all.float()
            wx_all = (y_obs_all[..., None] & oh_x_exp).float()
            dy_all = dh[:, 0] * wy_all
            dx_all = dh_x_exp * wx_all

            # Touch each timestep in [-w_max:0] once, then sum slices via ONE indicator matmul.
            slice_flat = torch.stack(
                [
                    self._slice_stats_flat(
                        dy_all[:, w_max - hi : w_max - lo],
                        wy_all[:, w_max - hi : w_max - lo],
                        dx_all[:, w_max - hi : w_max - lo],
                        wx_all[:, w_max - hi : w_max - lo],
                    )
                    for lo, hi in zip(sorted_cuts[:-1], sorted_cuts[1:])
                ],
                dim=0,
            )  # (S, B, F)

            n_sys = ind.size(0)
            sys_flat = (ind @ slice_flat.flatten(1)).view(n_sys * b, -1)

            # Unpack and solve ALL (full + oos_tr) systems in ONE vectorized pass.
            gram, rhs, dy_mean, dx_mean, var_y, has_hist, n_y, reg_diag = (
                self._unpack_systems(sys_flat, p_dim)
            )
            usable_sys = has_hist & has_fut_p.repeat(n_sys, 1)
            usable_sys_3d = usable_sys.view(n_sys, b, p_dim)
            dy_mean_3d = dy_mean.view(n_sys, b, 1)
            dx_mean_3d = dx_mean.view(n_sys, b, p_dim)
            n_y_3d = n_y.view(n_sys, b, 1)

            # Build centered future features for the n_u unique full windows and solve beta + leverage together.
            usable_u = usable_sys_3d[:n_u]  # (n_u, B, P)
            fut_mask_u = (of_x_exp.unsqueeze(0) & usable_u.unsqueeze(2)).float()
            dxf_u = (df_x_exp.unsqueeze(0) - dx_mean_3d[:n_u].unsqueeze(2)) * fut_mask_u
            dxf_u_flat = dxf_u.reshape(n_u * b, h, p_dim)

            full_rhs = torch.cat((rhs[: n_u * b], dxf_u_flat.transpose(1, 2)), dim=-1)
            full_sol = _solve_spd(gram[: n_u * b], full_rhs)
            betas_u = (full_sol[:, :, 0] * usable_sys[: n_u * b].float()).view(n_u, b, p_dim)
            u_lev = full_sol[:, :, 1:].transpose(1, 2)  # (n_u * B, H, P)

            if n_sys > n_u:
                betas_tr = (
                    _solve_spd(gram[n_u * b :], rhs[n_u * b :]).squeeze(-1)
                    * usable_sys[n_u * b :].float()
                ).view(n_sys - n_u, b, p_dim)
                betas_sys = torch.cat((betas_u, betas_tr), dim=0)
            else:
                betas_sys = betas_u

            rhs_u = rhs.view(n_sys, b, p_dim)[:n_u]
            vy_u = var_y.view(n_sys, b, 1)[:n_u]
            ny_u = n_y_3d[:n_u]
            reg_u = reg_diag.view(n_sys, b, p_dim)[:n_u]
            var_res_u = (
                vy_u
                - (betas_u * rhs_u).sum(dim=-1, keepdim=True)
                - (reg_u * betas_u.square()).sum(dim=-1, keepdim=True)
            ).clamp_min(0.0)
            valid_r2_u = (ny_u >= 2.0) & (vy_u > 1e-6)
            r2_u = torch.where(
                valid_r2_u,
                (1.0 - var_res_u / vy_u.clamp_min(1e-6)).clamp(0.0, 1.0),
                torch.zeros_like(vy_u),
            )
            resid_u = torch.where(
                valid_r2_u, var_res_u.sqrt().clamp_max(5.0), torch.zeros_like(vy_u)
            )
            log_ny_u = torch.log1p(ny_u) / 8.0

            deltas_u = (
                torch.bmm(dxf_u_flat, betas_u.reshape(n_u * b, p_dim, 1))
                .view(n_u, b, h, 1)
                .clamp(-10.0, 10.0)
            )
            lev_u = (
                (dxf_u_flat * u_lev).sum(dim=-1, keepdim=True).clamp_min(0.0)
                / ny_u.reshape(n_u * b, 1, 1).clamp_min(1.0)
            ).view(n_u, b, h, 1)
            log_lev_u = torch.log1p(lev_u).clamp_max(5.0)

            # Leak-free OOS validation grouped by unique val_len: subtract the validation tail
            # from the harmonic Gram/RHS so the baseline never peeks at the OOS tail.
            oos_u = torch.zeros((n_u, b, 1), device=x.device, dtype=torch.float32)
            d_basis = phi_h.size(-1)
            ph_exp = phi_h.expand(b, w_max, d_basis)
            for vl, u_ids, s_ids in vl_groups:
                m = u_ids.size(0)
                oh_v = oh[:, :, -vl:].float()
                xv_v = xh[:, :, -vl:] * oh_v
                ph_v = ph_exp[:, -vl:]
                if uniform_t:
                    rhs_v = (xv_v.reshape(b * k, vl) @ phi_h[0, -vl:]).view(b, k, d_basis)
                else:
                    rhs_v = torch.bmm(xv_v, ph_v)
                ph_vk = ph_v[:, None].expand(b, k, vl, d_basis).reshape(b * k, vl, d_basis)
                gram_v = torch.bmm(
                    (ph_vk * oh_v.reshape(b * k, vl, 1)).transpose(1, 2), ph_vk
                ).view(b, k, d_basis, d_basis)
                n_v = oh_v.sum(dim=2, keepdim=True)
                theta_tr = self._solve_harmonic_theta(
                    gram_h_full - gram_v,
                    rhs_h_full - rhs_v,
                    (n_h_full - n_v).clamp_min(1.0),
                )
                if uniform_t:
                    base_val_clean = (
                        theta_tr.reshape(b * k, d_basis) @ phi_h[0, -vl:].T
                    ).view(b, k, vl)
                else:
                    base_val_clean = torch.bmm(theta_tr, ph_v.transpose(1, 2))
                dh_val_clean = xh[:, :, -vl:] - base_val_clean
                # Recompute lag features for the validation tail using pre-tail history context.
                ctx_lag = min(2, w_max - vl)
                if ctx_lag > 0:
                    dh_x_cat = torch.cat(
                        (
                            dh[:, 1:, w_max - vl - ctx_lag : w_max - vl].transpose(1, 2),
                            dh_val_clean[:, 1:].transpose(1, 2),
                        ),
                        dim=1,
                    )
                    oh_x_cat = oh[:, 1:, w_max - vl - ctx_lag :].transpose(1, 2)
                    t_cat = th[:, w_max - vl - ctx_lag :]
                    _, _, dh_x_val_exp, _ = self._expand_features(
                        dh_x_cat[:, :ctx_lag],
                        oh_x_cat[:, :ctx_lag],
                        dh_x_cat[:, ctx_lag:],
                        oh_x_cat[:, ctx_lag:],
                        t_cat[:, :ctx_lag],
                        t_cat[:, ctx_lag:],
                        has_fut_any,
                    )
                else:
                    dh_x_val_exp = dh_x_exp[:, -vl:]

                oos_batch = self._eval_oos(
                    dh_val_clean[:, 0].repeat(m, 1),
                    dh_x_val_exp.repeat(m, 1, 1),
                    wy_all[:, -vl:].repeat(m, 1),
                    wx_all[:, -vl:].repeat(m, 1, 1),
                    n_y_3d.index_select(0, s_ids).reshape(m * b, 1),
                    dy_mean_3d.index_select(0, s_ids).reshape(m * b, 1),
                    dx_mean_3d.index_select(0, s_ids).reshape(m * b, p_dim),
                    (
                        usable_u.index_select(0, u_ids)
                        & usable_sys_3d.index_select(0, s_ids)
                    ).reshape(m * b, p_dim),
                    betas_sys.index_select(0, s_ids).reshape(m * b, p_dim),
                ).view(m, b, 1)
                oos_u.index_copy_(0, u_ids, oos_batch)

            scale_scalars_u = torch.cat((r2_u, resid_u, oos_u, log_ny_u), dim=-1)  # (n_u, B, 4)
            if scale_idx is None:
                deltas, log_levs, betas, scale_scalars = (
                    deltas_u,
                    log_lev_u,
                    betas_u,
                    scale_scalars_u,
                )
            else:
                deltas = deltas_u.index_select(0, scale_idx)
                log_levs = log_lev_u.index_select(0, scale_idx)
                betas = betas_u.index_select(0, scale_idx)
                scale_scalars = scale_scalars_u.index_select(0, scale_idx)

            n_scales = len(self.windows)
            scale_feats = (
                torch.cat(
                    (
                        deltas,
                        scale_scalars.unsqueeze(2).expand(-1, -1, h, -1),
                        log_levs,
                    ),
                    dim=-1,
                )
                .permute(1, 2, 0, 3)
                .reshape(b, h, 6 * n_scales)
            )

            parts = [scale_feats]
            if distinct is not None:
                pi, pj = self._pair_i, self._pair_j
                abs_diff = (
                    deltas.index_select(0, pi) - deltas.index_select(0, pj)
                ).abs().clamp_max(10.0)
                norms = betas.norm(dim=-1, keepdim=True)
                ni, nj = norms.index_select(0, pi), norms.index_select(0, pj)
                both = (ni > 1e-6) & (nj > 1e-6)
                cos_ij = (
                    (betas.index_select(0, pi) * betas.index_select(0, pj)).sum(
                        dim=-1, keepdim=True
                    )
                    / (ni * nj).clamp_min(1e-8)
                ).clamp(-1.0, 1.0)
                beta_disagree = torch.where(
                    both & distinct, 1.0 - cos_ij, torch.zeros_like(cos_ij)
                )
                pair_feats = (
                    torch.cat(
                        (abs_diff, beta_disagree.unsqueeze(2).expand(-1, -1, h, -1)),
                        dim=-1,
                    )
                    .permute(1, 2, 0, 3)
                    .reshape(b, h, 2 * pi.numel())
                )
                parts.append(pair_feats)

            has_fut_f = has_fut.float()
            parts.append(has_fut_f)
            feats = torch.cat(parts, dim=-1) * has_fut_f
        return self.proj(feats.to(self.proj[0].weight.dtype))
