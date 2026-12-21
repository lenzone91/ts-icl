"""Attention heads and closed-form innovation ridge over observed history."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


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
    ) -> torch.Tensor:
        v = self.value(target)
        z = F.scaled_dot_product_attention(
            query.to(v)[:, None],
            key.to(v)[:, None],
            v[:, None],
            attn_mask=mask[:, None, None],
        )
        return self.out(z[:, 0])


class CovariateRetrieval(_TargetRead):
    """Match each forecast query to the mean observed covariate embedding at each past step."""

    def __init__(self, d: int, d_in: int | None = None) -> None:
        super().__init__(d, d_in)
        d_in = d if d_in is None else d_in
        # Bias-free key projection keeps NaN-padded futures identical to past-only inputs.
        self.key = nn.Linear(d_in, 16, bias=False)
        self.query = nn.Linear(d, 16)

    def query_key(
        self,
        q: torch.Tensor,
        cov_raw: torch.Tensor,
        observed: torch.Tensor,
        length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs_f = observed.to(cov_raw.dtype)
        pooled = (cov_raw * obs_f.unsqueeze(-1)).sum(dim=1) / obs_f.sum(
            dim=1
        ).clamp_min(1.0).unsqueeze(-1)
        query = self.query(q)
        if pooled.size(1) > length:
            query = query + self.key(pooled[:, length:])
        return query, self.key(pooled[:, :length])

    def _univariate_mean(
        self, target: torch.Tensor, mask: torch.Tensor, horizon: int
    ) -> torch.Tensor:
        """Exact O(1) limit when C == 0: zero keys reduce SDPA to the masked history mean."""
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
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if cov.size(1) == 0:
            return self._univariate_mean(target, mask, q.size(1))
        query, key = self.query_key(q, cov, observed, target.size(1))
        return self._read(query, key, target, mask)


class PeriodicRetrieval(_TargetRead):
    """Match past and future phases with a learned weight per period."""

    def __init__(self, d: int, d_in: int | None = None) -> None:
        super().__init__(d, d_in)
        periods = torch.tensor([2.0, 7.0, 12.0, 24.0, 48.0, 168.0, 365.0, 720.0])
        self.register_buffer("omega", 2 * torch.pi / periods)
        self.weight = nn.Parameter(torch.ones_like(periods))

    def query_key(
        self, context: torch.Tensor, queries: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = context.size(0)
        uniform = batch > 1 and context.stride(0) == 0 and queries.stride(0) == 0
        ctx_u = context[:1] if uniform else context
        qry_u = queries[:1] if uniform else queries
        phase = torch.cat((ctx_u, qry_u), dim=1).float() * self.omega
        features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        key, query = features.split((context.size(1), queries.size(1)), dim=1)
        query = query * (self.weight.repeat(2) * 4.0)
        if uniform:
            key = key.expand(batch, -1, -1)
            query = query.expand(batch, -1, -1)
        return query, key

    def forward(
        self,
        target: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        query, key = self.query_key(context, queries)
        return self._read(query, key, target, mask)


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
) -> torch.Tensor:
    """Compute `retrieve(...) + periodic_read(...)` with O(1) univariate shortcut or 2-head SDPA."""
    if cov_raw.size(1) == 0:
        return retrieve._univariate_mean(target, mask, q.size(1)) + periodic_read(
            target, context, queries, mask
        )

    b, length, _ = target.shape
    horizon = q.size(1)
    q_cov, k_cov = retrieve.query_key(q, cov_raw, cov_observed, length)
    q_per, k_per = periodic_read.query_key(context, queries)

    w_v = torch.cat((retrieve.value.weight, periodic_read.value.weight), dim=0)
    b_v = torch.cat((retrieve.value.bias, periodic_read.value.bias), dim=0)
    v_both = F.linear(target, w_v, b_v).view(b, length, 2, 16).transpose(1, 2)
    q_both = torch.stack((q_cov.to(v_both), q_per.to(v_both)), dim=1)
    k_both = torch.stack((k_cov.to(v_both), k_per.to(v_both)), dim=1)
    z = F.scaled_dot_product_attention(
        q_both, k_both, v_both, attn_mask=mask[:, None, None]
    )
    w_o = torch.cat((retrieve.out.weight, periodic_read.out.weight), dim=1)
    return F.linear(z.transpose(1, 2).reshape(b, horizon, 32), w_o)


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
        return torch.stack(((d * r0 - b12 * r1) / det, (a * r1 - b12 * r0) / det), dim=-1)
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
        usable_only: bool = True,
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
        self.usable_only = usable_only

        n_scales = len(self.windows)
        n_pairs = n_scales * (n_scales - 1) // 2
        # Per scale: (delta, r2, resid_std, oos_r2).
        # Per pair: (|delta_i - delta_j|, 1 - cos(beta_i, beta_j)).
        # Global: has_fut.
        self.num_features = 4 * n_scales + 2 * n_pairs + 1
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
        t_all = torch.cat((th[:1], tf[:1]), dim=1) if uniform_t else torch.cat((th, tf), dim=1)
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
            theta_all[start:stop] = torch.cholesky_solve(rhs, chol).squeeze(-1).view(bs, k, d)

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
    def _slice_stats(
        y_s: torch.Tensor,
        wy_s: torch.Tensor,
        x_s: torch.Tensor,
        wx_s: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Accumulate exact additive uncentered sufficient statistics on one disjoint slice."""
        c = x_s.size(-1)
        n_y = wy_s.sum(dim=1, keepdim=True)
        s_y = y_s.sum(dim=1, keepdim=True)
        s_yy = y_s.square().sum(dim=1, keepdim=True)
        n_x = wx_s.sum(dim=1)
        s_x = x_s.sum(dim=1)
        a_mat = torch.cat((x_s, wx_s), dim=-1)
        b_mat = torch.cat((x_s, wx_s, y_s.unsqueeze(-1)), dim=-1)
        p = torch.bmm(a_mat.transpose(1, 2), b_mat)
        s_xx = p[:, :c, :c]
        s_wx = p[:, c:, :c]
        s_ww = p[:, c:, c : 2 * c]
        s_xy = p[:, :c, 2 * c]
        s_wy = p[:, c:, 2 * c]
        return n_y, s_y, s_yy, n_x, s_x, s_xx, s_wx, s_ww, s_xy, s_wy

    def _stats_to_system(
        self,
        stats: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstruct exact centered ridge `(gram, rhs, dy_mean, dx_mean, var_y, has_hist)`."""
        n_y, s_y, s_yy, n_x, s_x, s_xx, s_wx, s_ww, s_xy, s_wy = stats
        denom = n_y.clamp_min(1.0)
        dy_mean = s_y / denom
        var_y = (s_yy / denom - dy_mean.square()).clamp_min(0.0)
        dx_mean = s_x / n_x.clamp_min(1.0)  # (B, C)

        rhs = ((s_xy - dx_mean * s_wy) / denom).unsqueeze(-1)  # (B, C, 1)
        xm_i = dx_mean.unsqueeze(-1)  # (B, C, 1)
        xm_j = dx_mean.unsqueeze(-2)  # (B, 1, C)
        gram = (
            s_xx - xm_i * s_wx - xm_j * s_wx.transpose(1, 2) + (xm_i * xm_j) * s_ww
        ) / denom.unsqueeze(-1)
        gram.diagonal(dim1=-2, dim2=-1).add_(self.ridge_lambda)
        return gram, rhs, dy_mean, dx_mean, var_y, n_x > 0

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
        w = dh_w.size(-1)
        has_hist = oh_w[:, 1:].any(dim=-1)
        usable = has_hist & has_fut_any if self.usable_only else has_hist

        y_obs = oh_w[:, 0]
        x_obs = oh_w[:, 1:].transpose(1, 2)
        if self.usable_only:
            x_obs = x_obs & usable[:, None, :]
        wy = y_obs.float()
        wx = (y_obs[..., None] & x_obs).float()
        dy = dh_w[:, 0] * wy
        dx = dh_w[:, 1:].transpose(1, 2) * wx

        full_stats = self._slice_stats(dy, wy, dx, wx)
        gram, rhs, _, dx_mean, var_y, _ = self._stats_to_system(full_stats)
        beta = _solve_spd(gram, rhs) * usable.float()
        var_res = (
            var_y
            - (beta * rhs.squeeze(-1)).sum(dim=-1, keepdim=True)
            - self.ridge_lambda * beta.square().sum(dim=-1, keepdim=True)
        ).clamp_min(0.0)
        r2 = (1.0 - var_res / var_y.clamp_min(1e-6)).clamp(0.0, 1.0)
        resid_std = var_res.sqrt().clamp_max(5.0)

        oos_r2 = torch.zeros_like(r2)
        if w >= 8:
            val_len = max(2, min(w // 4, 64))
            tr_len = w - val_len
            tr_stats = self._slice_stats(
                dy[:, :tr_len], wy[:, :tr_len], dx[:, :tr_len], wx[:, :tr_len]
            )
            g_tr, r_tr, dym_tr, dxm_tr, _, tr_has = self._stats_to_system(tr_stats)
            usable_tr = usable & tr_has
            beta_tr = _solve_spd(g_tr, r_tr) * usable_tr.float()
            oos_r2 = self._eval_oos(
                dh_w[:, 0, tr_len:],
                dh_w[:, 1:, tr_len:].transpose(1, 2),
                wy[:, tr_len:],
                wx[:, tr_len:],
                tr_stats[0],
                dym_tr,
                dxm_tr,
                usable_tr,
                beta_tr,
            )

        fut_mask = (of.transpose(1, 2) & usable[:, None]).float()
        dxf_c = (df_cov.transpose(1, 2) - dx_mean.unsqueeze(1)) * fut_mask
        delta = torch.bmm(dxf_c, beta.unsqueeze(-1)).clamp(-10.0, 10.0)
        return delta, r2, resid_std, oos_r2, beta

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
        val_count = wy_val.sum(dim=1, keepdim=True)
        val_denom = val_count.clamp_min(1.0)
        dy_val = (dh_y_val - dy_mean_tr) * wy_val
        dx_val = (dh_x_val - dx_mean_tr.unsqueeze(1)) * (wx_val * usable_tr[:, None, :].float())
        dy_val_hat = torch.bmm(dx_val, beta_tr.unsqueeze(-1)).squeeze(-1) * wy_val
        mse_base = dy_val.square().sum(dim=1, keepdim=True) / val_denom
        mse_pred = ((dy_val - dy_val_hat) * wy_val).square().sum(dim=1, keepdim=True) / val_denom
        valid_oos = (tr_count >= 2.0) & (val_count >= 2.0) & (mse_base > 1e-6)
        raw_oos = (1.0 - mse_pred / mse_base.clamp_min(1e-6)).clamp(-1.0, 1.0)
        return torch.where(valid_oos, raw_oos, torch.zeros_like(raw_oos))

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
            b = x.size(0)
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

            # Deduplicate effective window lengths and partition [-w_max:0] into disjoint slices.
            eff_wins = [min(w_max, win) for win in self.windows]
            unique_wins = list(dict.fromkeys(eff_wins))
            cuts = {0}
            val_lens: dict[int, int] = {}
            for w in unique_wins:
                cuts.add(w)
                if w >= 8:
                    vl = max(2, min(w // 4, 64))
                    val_lens[w] = vl
                    cuts.add(vl)
            sorted_cuts = sorted(cuts)

            y_obs_all = oh[:, 0]
            x_obs_all = oh[:, 1:].transpose(1, 2)
            if self.usable_only:
                x_obs_all = x_obs_all & has_fut_any[:, None, :]
            wy_all = y_obs_all.float()
            wx_all = (y_obs_all[..., None] & x_obs_all).float()
            dy_all = dh[:, 0] * wy_all
            dx_all = dh[:, 1:].transpose(1, 2) * wx_all

            # Touch each timestep in [-w_max:0] at most once across all scales and OOS splits.
            slice_list: list[tuple[torch.Tensor, ...]] = []
            cut_to_idx = {c: idx for idx, c in enumerate(sorted_cuts)}
            for lo, hi in zip(sorted_cuts[:-1], sorted_cuts[1:]):
                s0, s1 = w_max - hi, w_max - lo
                slice_list.append(
                    self._slice_stats(
                        dy_all[:, s0:s1],
                        wy_all[:, s0:s1],
                        dx_all[:, s0:s1],
                        wx_all[:, s0:s1],
                    )
                )

            def sum_slices(lo_cut: int, hi_cut: int) -> tuple[torch.Tensor, ...]:
                i0, i1 = cut_to_idx[lo_cut], cut_to_idx[hi_cut]
                if i1 - i0 == 1:
                    return slice_list[i0]
                return tuple(
                    sum(slice_list[idx][field] for idx in range(i0, i1))
                    for field in range(len(slice_list[0]))
                )

            # Assemble all (full + oos_tr) ridge systems and solve in ONE batched call.
            grams: list[torch.Tensor] = []
            rhss: list[torch.Tensor] = []
            win_meta: dict[int, tuple] = {}
            for w in unique_wins:
                full_stats = sum_slices(0, w)
                g_f, r_f, _, dxm_f, vy_f, has_hist_w = self._stats_to_system(full_stats)
                usable = has_hist_w & has_fut_any if self.usable_only else has_hist_w
                full_idx = len(grams)
                grams.append(g_f)
                rhss.append(r_f)

                tr_info = None
                if w in val_lens:
                    vl = val_lens[w]
                    tr_stats = sum_slices(vl, w)
                    g_t, r_t, dym_t, dxm_t, _, tr_has = self._stats_to_system(tr_stats)
                    usable_tr = usable & tr_has
                    tr_idx = len(grams)
                    grams.append(g_t)
                    rhss.append(r_t)
                    tr_info = (tr_idx, vl, tr_stats[0], dym_t, dxm_t, usable_tr)
                win_meta[w] = (full_idx, usable, r_f, dxm_f, vy_f, tr_info)

            betas_all = _solve_spd(torch.cat(grams, dim=0), torch.cat(rhss, dim=0)).split(
                b, dim=0
            )

            cache: dict[int, tuple[torch.Tensor, ...]] = {}
            dh_x_all = dh[:, 1:].transpose(1, 2)
            for w, (full_idx, usable, r_f, dxm_f, vy_f, tr_info) in win_meta.items():
                beta = betas_all[full_idx] * usable.float()
                var_res = (
                    vy_f
                    - (beta * r_f.squeeze(-1)).sum(dim=-1, keepdim=True)
                    - self.ridge_lambda * beta.square().sum(dim=-1, keepdim=True)
                ).clamp_min(0.0)
                r2 = (1.0 - var_res / vy_f.clamp_min(1e-6)).clamp(0.0, 1.0)
                resid_std = var_res.sqrt().clamp_max(5.0)

                oos_r2 = torch.zeros_like(r2)
                if tr_info is not None:
                    tr_idx, vl, tr_count, dym_t, dxm_t, usable_tr = tr_info
                    beta_tr = betas_all[tr_idx] * usable_tr.float()
                    oos_r2 = self._eval_oos(
                        dh[:, 0, -vl:],
                        dh_x_all[:, -vl:],
                        wy_all[:, -vl:],
                        wx_all[:, -vl:],
                        tr_count,
                        dym_t,
                        dxm_t,
                        usable_tr,
                        beta_tr,
                    )

                fut_mask = (of_t & usable[:, None]).float()
                dxf_c = (df_cov_t - dxm_f.unsqueeze(1)) * fut_mask
                delta = torch.bmm(dxf_c, beta.unsqueeze(-1)).clamp(-10.0, 10.0)
                cache[w] = (delta, r2, resid_std, oos_r2, beta)

            deltas: list[torch.Tensor] = []
            betas: list[torch.Tensor] = []
            feat_parts: list[torch.Tensor] = []
            for w in eff_wins:
                delta, r2, resid_std, oos_r2, beta = cache[w]
                deltas.append(delta)
                betas.append(beta)
                feat_parts.extend(
                    (
                        delta,
                        r2[:, None].expand_as(delta),
                        resid_std[:, None].expand_as(delta),
                        oos_r2[:, None].expand_as(delta),
                    )
                )

            # Pairwise cross-window disagreements (|delta_i - delta_j| and 1 - cos(beta_i, beta_j)).
            norms = [bt.norm(dim=-1, keepdim=True) for bt in betas]
            n_scales = len(eff_wins)
            for i in range(n_scales):
                for j in range(i + 1, n_scales):
                    if eff_wins[i] == eff_wins[j]:
                        zeros = torch.zeros_like(deltas[i])
                        feat_parts.extend((zeros, zeros))
                    else:
                        abs_diff = (deltas[i] - deltas[j]).abs().clamp_max(10.0)
                        both = (norms[i] > 1e-6) & (norms[j] > 1e-6)
                        cos_ij = (
                            (betas[i] * betas[j]).sum(dim=-1, keepdim=True)
                            / (norms[i] * norms[j]).clamp_min(1e-8)
                        ).clamp(-1.0, 1.0)
                        beta_disagree = torch.where(
                            both, 1.0 - cos_ij, torch.zeros_like(cos_ij)
                        )
                        feat_parts.extend(
                            (abs_diff, beta_disagree[:, None].expand_as(abs_diff))
                        )

            has_fut_f = has_fut.float()
            feat_parts.append(has_fut_f)
            feats = torch.cat(feat_parts, dim=-1) * has_fut_f
        return self.proj(feats.to(self.proj[0].weight.dtype))
