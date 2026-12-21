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
    """Solve batched strictly-SPD ridge systems `(N, C, C) x = (N, C, 1)` without error sync."""
    c = gram.size(-1)
    if c == 1:
        return (rhs / gram).squeeze(-1)
    if c == 2:
        a = gram[:, 0, 0]
        b12 = gram[:, 0, 1]
        d = gram[:, 1, 1]
        det = (a * d - b12 * b12).clamp_min(1e-12)
        r0 = rhs[:, 0, 0]
        r1 = rhs[:, 1, 0]
        return torch.stack(
            ((d * r0 - b12 * r1) / det, (a * r1 - b12 * r0) / det), dim=-1
        )
    return torch.linalg.solve_ex(gram, rhs, check_errors=False)[0].squeeze(-1)


class FourierInnovationRidge(nn.Module):
    """Multi-scale closed-form multivariate ridge on calendar-harmonic innovations."""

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
                6.0,
                7.0,
                8.0,
                12.0,
                14.0,
                24.0,
                48.0,
                56.0,
                84.0,
                96.0,
                168.0,
                336.0,
                365.0,
                672.0,
            ]
        )
        self.register_buffer("omega", 2.0 * math.pi / periods)
        reg = torch.full((2 * len(periods) + 1,), harmonic_lambda, dtype=torch.float32)
        reg[0] = 1e-4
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
        # Per scale: (delta, r2, resid_std, oos_r2).
        # Per pair: (|delta_i - delta_j|, 1 - cos(beta_i, beta_j)).
        # Global: has_fut.
        self.num_features = 4 * n_scales + 2 * len(pair_i) + 1
        # Bias-free MLP masked by future observation keeps NaN-padded futures
        # strictly identical to past-only inputs (0 -> 0).
        hidden = 64
        self.proj = nn.Sequential(
            nn.Linear(self.num_features, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, d_model, bias=False),
        )
        nn.init.normal_(self.proj[-1].weight, std=0.01)

    def _harmonic_baselines(
        self,
        xh: torch.Tensor,
        oh: torch.Tensor,
        th: torch.Tensor,
        tf: torch.Tensor,
        *,
        need_fut_target: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k, w = xh.shape
        h = tf.size(1)
        uniform_t = b == 1 or (th.stride(0) == 0 and tf.stride(0) == 0)
        t_all = (
            torch.cat((th[:1], tf[:1]), dim=1)
            if uniform_t
            else torch.cat((th, tf), dim=1)
        )
        ang = t_all[..., None] * self.omega.float()
        phi = torch.cat(
            (torch.ones_like(t_all[..., None]), ang.cos(), ang.sin()), dim=-1
        )
        phi_h, phi_f = phi[:, :w], phi[:, w:]
        d = phi.size(-1)
        reg = self.harmonic_reg.to(device=xh.device, dtype=torch.float32)

        oh_f = oh.float()
        xv = xh * oh_f
        n_obs = oh_f.sum(dim=2, keepdim=True).clamp_min(1.0)
        if uniform_t:
            rhs_all = (xv.reshape(b * k, w) @ phi_h[0]).view(b, k, d) / n_obs
        else:
            rhs_all = torch.bmm(xv, phi_h) / n_obs

        theta_all = torch.empty((b, k, d), device=xh.device, dtype=torch.float32)
        ph_exp = phi_h.expand(b, w, d)
        # Solve channel-wise SPD harmonic ridge via Cholesky in bounded chunks.
        chunk = max(1, 64 // max(k, 1))
        for start in range(0, b, chunk):
            stop = min(b, start + chunk)
            bs = stop - start
            bk = bs * k
            ph = ph_exp[start:stop, None].expand(bs, k, w, d).reshape(bk, w, d)
            ow = oh_f[start:stop].reshape(bk, w)
            no = n_obs[start:stop].reshape(bk, 1, 1)
            gram = torch.bmm((ph * ow[..., None]).transpose(1, 2), ph) / no
            gram.diagonal(dim1=-2, dim2=-1).add_(reg)
            chol = torch.linalg.cholesky_ex(gram, check_errors=False)[0]
            rhs = rhs_all[start:stop].reshape(bk, d, 1)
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
        return base_h, base_f

    @staticmethod
    def _slice_stats_flat(
        y_s: torch.Tensor,
        wy_s: torch.Tensor,
        x_s: torch.Tensor,
        wx_s: torch.Tensor,
    ) -> torch.Tensor:
        """Pack exact additive sufficient statistics of one slice into `(B, 3 + 2C + 3C^2)`.

        Because `wx_s` is binary `{0, 1}`, `n_x = diag(W_x^T W_x)` and `s_x = diag(W_x^T X)`
        follow directly from the single Gram matmul without extra reductions.
        """
        b, _, c = x_s.shape
        cc = c * c
        a_mat = torch.cat((x_s, wx_s), dim=-1)
        b_mat = torch.cat((x_s, wx_s, y_s.unsqueeze(-1)), dim=-1)
        p = torch.bmm(a_mat.transpose(1, 2), b_mat)  # (B, 2C, 2C + 1)
        return torch.cat(
            (
                wy_s.sum(dim=1, keepdim=True),
                y_s.sum(dim=1, keepdim=True),
                y_s.square().sum(dim=1, keepdim=True),
                p[:, :c, 2 * c],  # s_xy
                p[:, c:, 2 * c],  # s_wy
                p[:, :c, :c].reshape(b, cc),  # s_xx
                p[:, c:, :c].reshape(b, cc),  # s_wx
                p[:, c:, c : 2 * c].reshape(b, cc),  # s_ww
            ),
            dim=-1,
        )

    def _unpack_systems(
        self,
        flat: torch.Tensor,
        c: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Reconstruct batched centered ridge `(gram, rhs, dy_mean, dx_mean, var_y, has_hist, n_y)`."""
        cc = c * c
        n_y = flat[:, 0:1]
        s_y = flat[:, 1:2]
        s_yy = flat[:, 2:3]
        s_xy = flat[:, 3 : 3 + c]
        s_wy = flat[:, 3 + c : 3 + 2 * c]
        off = 3 + 2 * c
        s_xx = flat[:, off : off + cc].view(-1, c, c)
        s_wx = flat[:, off + cc : off + 2 * cc].view(-1, c, c)
        s_ww = flat[:, off + 2 * cc : off + 3 * cc].view(-1, c, c)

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
        gram.diagonal(dim1=-2, dim2=-1).add_(self.ridge_lambda)
        return gram, rhs, dy_mean, dx_mean, var_y, n_x > 0, n_y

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

        gram, rhs, dy_mean, dx_mean, var_y, has_hist, n_y = self._unpack_systems(flat, c)
        usable_all = has_hist & has_fut_any.repeat(flat.size(0) // b, 1)
        betas = _solve_spd(gram, rhs) * usable_all.float()

        beta = betas[:b]
        usable = usable_all[:b]
        rhs_f = rhs[:b].squeeze(-1)
        vy_f = var_y[:b]
        var_res = (
            vy_f
            - (beta * rhs_f).sum(dim=-1, keepdim=True)
            - self.ridge_lambda * beta.square().sum(dim=-1, keepdim=True)
        ).clamp_min(0.0)
        r2 = (1.0 - var_res / vy_f.clamp_min(1e-6)).clamp(0.0, 1.0)
        resid_std = var_res.sqrt().clamp_max(5.0)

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
            h = queries.size(1)
            w_max = min(t_len, max(self.windows))
            th = context[:, -w_max:, 0].float()
            tf = queries[..., 0].float()
            xh = x[:, :, t_len - w_max : t_len, 0].float()
            oh = observed[:, :, t_len - w_max : t_len]
            xf = x[:, 1:, t_len:, 0].float()
            of = observed[:, 1:, t_len:]

            base_h, base_f_cov = self._harmonic_baselines(
                xh, oh, th, tf, need_fut_target=False
            )
            dh = xh - base_h
            df_cov_t = (xf - base_f_cov).transpose(1, 2)  # (B, H, C)
            of_t = of.transpose(1, 2)  # (B, H, C)

            has_fut_any = of.any(dim=-1)
            global_usable = oh[:, 1:].any(dim=-1) & has_fut_any
            has_fut = (of_t & global_usable[:, None]).any(dim=-1, keepdim=True)

            sorted_cuts, n_u, ind, vl_groups, scale_idx, distinct = self._window_plan(
                w_max, x.device
            )

            y_obs_all = oh[:, 0]
            x_obs_all = oh[:, 1:].transpose(1, 2) & has_fut_any[:, None, :]
            wy_all = y_obs_all.float()
            wx_all = (y_obs_all[..., None] & x_obs_all).float()
            dh_x_all = dh[:, 1:].transpose(1, 2)
            dy_all = dh[:, 0] * wy_all
            dx_all = dh_x_all * wx_all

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
            gram, rhs, dy_mean, dx_mean, var_y, has_hist, n_y = self._unpack_systems(
                sys_flat, c
            )
            usable_sys = has_hist & has_fut_any.repeat(n_sys, 1)
            betas_sys = (_solve_spd(gram, rhs) * usable_sys.float()).view(n_sys, b, c)
            usable_sys_3d = usable_sys.view(n_sys, b, c)
            dy_mean_3d = dy_mean.view(n_sys, b, 1)
            dx_mean_3d = dx_mean.view(n_sys, b, c)
            n_y_3d = n_y.view(n_sys, b, 1)

            # Vectorized full-window metrics and horizon deltas across all unique scales.
            betas_u = betas_sys[:n_u]  # (n_u, B, C)
            usable_u = usable_sys_3d[:n_u]  # (n_u, B, C)
            rhs_u = rhs.view(n_sys, b, c)[:n_u]
            vy_u = var_y.view(n_sys, b, 1)[:n_u]
            var_res_u = (
                vy_u
                - (betas_u * rhs_u).sum(dim=-1, keepdim=True)
                - self.ridge_lambda * betas_u.square().sum(dim=-1, keepdim=True)
            ).clamp_min(0.0)
            r2_u = (1.0 - var_res_u / vy_u.clamp_min(1e-6)).clamp(0.0, 1.0)
            resid_u = var_res_u.sqrt().clamp_max(5.0)

            fut_mask_u = (of_t.unsqueeze(0) & usable_u.unsqueeze(2)).float()
            dxf_u = (df_cov_t.unsqueeze(0) - dx_mean_3d[:n_u].unsqueeze(2)) * fut_mask_u
            deltas_u = (
                torch.bmm(dxf_u.reshape(n_u * b, h, c), betas_u.reshape(n_u * b, c, 1))
                .view(n_u, b, h, 1)
                .clamp(-10.0, 10.0)
            )

            # Group OOS validation by unique val_len so shared tails (e.g. 256 & 2048 -> 64) run together.
            oos_u = torch.zeros((n_u, b, 1), device=x.device, dtype=torch.float32)
            for vl, u_ids, s_ids in vl_groups:
                m = u_ids.size(0)
                oos_batch = self._eval_oos(
                    dh[:, 0, -vl:].repeat(m, 1),
                    dh_x_all[:, -vl:].repeat(m, 1, 1),
                    wy_all[:, -vl:].repeat(m, 1),
                    wx_all[:, -vl:].repeat(m, 1, 1),
                    n_y_3d.index_select(0, s_ids).reshape(m * b, 1),
                    dy_mean_3d.index_select(0, s_ids).reshape(m * b, 1),
                    dx_mean_3d.index_select(0, s_ids).reshape(m * b, c),
                    (
                        usable_u.index_select(0, u_ids)
                        & usable_sys_3d.index_select(0, s_ids)
                    ).reshape(m * b, c),
                    betas_sys.index_select(0, s_ids).reshape(m * b, c),
                ).view(m, b, 1)
                oos_u.index_copy_(0, u_ids, oos_batch)

            scale_scalars_u = torch.cat((r2_u, resid_u, oos_u), dim=-1)  # (n_u, B, 3)
            if scale_idx is None:
                deltas, betas, scale_scalars = deltas_u, betas_u, scale_scalars_u
            else:
                deltas = deltas_u.index_select(0, scale_idx)
                betas = betas_u.index_select(0, scale_idx)
                scale_scalars = scale_scalars_u.index_select(0, scale_idx)

            n_scales = len(self.windows)
            scale_feats = (
                torch.cat(
                    (deltas, scale_scalars.unsqueeze(2).expand(-1, -1, h, -1)), dim=-1
                )
                .permute(1, 2, 0, 3)
                .reshape(b, h, 4 * n_scales)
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
