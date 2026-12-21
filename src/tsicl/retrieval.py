"""Attention heads and closed-form innovation ridge over observed history."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _TargetRead(nn.Module):
    def __init__(self, d, d_in=None):
        super().__init__()
        d_in = d if d_in is None else d_in
        self.out = nn.Linear(16, d, bias=False)
        self.value = nn.Linear(d_in, 16)

    def _read(self, query, key, target, mask):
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

    def __init__(self, d, d_in=None):
        super().__init__(d, d_in)
        d_in = d if d_in is None else d_in
        # Bias-free key projection keeps NaN-padded futures identical to past-only inputs.
        self.key = nn.Linear(d_in, 16, bias=False)
        self.query = nn.Linear(d, 16)

    def forward(self, q, target, cov, observed, mask):
        length = target.size(1)
        pooled = cov.sum(1) / observed.sum(1).clamp_min(1).unsqueeze(-1)
        query = self.query(q)
        if pooled.size(1) > length:
            query = query + self.key(pooled[:, length:])
        return self._read(query, self.key(pooled[:, :length]), target, mask)


class PeriodicRetrieval(_TargetRead):
    """Match past and future phases with a learned weight per period."""

    def __init__(self, d, d_in=None):
        super().__init__(d, d_in)
        periods = torch.tensor([2.0, 7.0, 12.0, 24.0, 48.0, 168.0, 365.0, 720.0])
        self.register_buffer("omega", 2 * torch.pi / periods)
        self.weight = nn.Parameter(torch.ones_like(periods))

    def forward(self, target, context, queries, mask):
        phase = torch.cat((context, queries), dim=1).float() * self.omega
        features = torch.cat((phase.sin(), phase.cos()), -1)
        key, query = features.split((context.size(1), queries.size(1)), dim=1)
        return self._read(query * self.weight.repeat(2) * 4, key, target, mask)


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
        self.windows = tuple(int(w) for w in windows)
        self.harmonic_lambda = harmonic_lambda
        self.ridge_lambda = ridge_lambda
        self.usable_only = usable_only

        n_scales = len(self.windows)
        n_pairs = n_scales * (n_scales - 1) // 2
        # Per scale: (delta, r2, resid_std, oos_r2).
        # Per pair: (delta_i - delta_j, |delta_i - delta_j|, 1 - cos(beta_i, beta_j)).
        # Global: has_fut.
        self.num_features = 4 * n_scales + 3 * n_pairs + 1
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k, w = xh.shape
        h = tf.size(1)
        t_all = torch.cat((th, tf), dim=1)
        ang = t_all[..., None] * self.omega.float()
        phi = torch.cat(
            (torch.ones_like(t_all[..., None]), ang.cos(), ang.sin()), dim=-1
        )
        phi_h, phi_f = phi[:, :w], phi[:, w:]
        d = phi.size(-1)
        reg = torch.full(
            (d,), self.harmonic_lambda, device=xh.device, dtype=torch.float32
        )
        reg[0] = 1e-4
        reg_diag = torch.diag(reg)

        oh_f = oh.float()
        base_h = torch.empty_like(xh)
        base_f = torch.empty((b, k, h), device=xh.device, dtype=torch.float32)
        # Solve channel-wise harmonic ridge in bounded chunks to keep peak VRAM tiny.
        chunk = max(1, 64 // max(k, 1))
        for start in range(0, b, chunk):
            stop = min(b, start + chunk)
            bs = stop - start
            bk = bs * k
            ph = phi_h[start:stop, None].expand(bs, k, w, d).reshape(bk, w, d)
            pf = phi_f[start:stop, None].expand(bs, k, h, d).reshape(bk, h, d)
            ow = oh_f[start:stop].reshape(bk, w)
            xv = xh[start:stop].reshape(bk, w) * ow
            n_obs = ow.sum(dim=1, keepdim=True).clamp_min(1.0)
            ph_w = ph * ow[..., None]
            gram = torch.bmm(ph_w.transpose(1, 2), ph) / n_obs[..., None]
            rhs = torch.bmm(ph_w.transpose(1, 2), xv.unsqueeze(-1)) / n_obs[..., None]
            theta = torch.linalg.solve(gram + reg_diag, rhs)
            base_h[start:stop] = torch.bmm(ph, theta).squeeze(-1).view(bs, k, w)
            base_f[start:stop] = torch.bmm(pf, theta).squeeze(-1).view(bs, k, h)
        return base_h, base_f

    def _fit_ridge(
        self,
        dy: torch.Tensor,
        dx: torch.Tensor,
        y_obs: torch.Tensor,
        x_obs: torch.Tensor,
        usable: torch.Tensor,
        eye: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve centered ridge on a history slice and return (beta, dy_mean, dx_mean, dy_c, dx_c)."""
        wy = y_obs.float()
        denom = wy.sum(dim=1, keepdim=True).clamp_min(1.0)
        dy_mean = (dy * wy).sum(dim=1, keepdim=True) / denom
        dy_c = (dy - dy_mean) * wy

        wx = (y_obs[..., None] & x_obs).float()
        dx_denom = wx.sum(dim=1, keepdim=True).clamp_min(1.0)
        dx_mean = (dx * wx).sum(dim=1, keepdim=True) / dx_denom
        dx_c = (dx - dx_mean) * wx

        gram = torch.bmm(dx_c.transpose(1, 2), dx_c) / denom[..., None]
        rhs = torch.bmm(dx_c.transpose(1, 2), dy_c.unsqueeze(-1)) / denom[..., None]
        beta = torch.linalg.solve(gram + self.ridge_lambda * eye, rhs).squeeze(-1)
        beta = beta.masked_fill(~usable, 0.0)
        return beta, dy_mean, dx_mean, dy_c, dx_c

    def _scale_summary(
        self,
        dh_w: torch.Tensor,
        oh_w: torch.Tensor,
        df_cov: torch.Tensor,
        of: torch.Tensor,
        has_fut_any: torch.Tensor,
        eye: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (delta, r2, resid_std, oos_r2, beta) for one history window."""
        w = dh_w.size(-1)
        has_hist = oh_w[:, 1:].any(dim=-1)
        usable = has_hist & has_fut_any if self.usable_only else has_hist

        y_obs = oh_w[:, 0]
        x_obs = oh_w[:, 1:].transpose(1, 2)
        if self.usable_only:
            x_obs = x_obs & usable[:, None, :]
        dy = dh_w[:, 0].masked_fill(~y_obs, 0.0)
        dx = dh_w[:, 1:].transpose(1, 2).masked_fill(~x_obs, 0.0)

        beta, _, dx_mean, dy_c, dx_c = self._fit_ridge(
            dy, dx, y_obs, x_obs, usable, eye
        )
        wy = y_obs.float()
        denom = wy.sum(dim=1, keepdim=True).clamp_min(1.0)
        dy_hat = torch.bmm(dx_c, beta.unsqueeze(-1)).squeeze(-1) * wy
        var_y = dy_c.square().sum(dim=1, keepdim=True) / denom
        var_res = ((dy_c - dy_hat) * wy).square().sum(dim=1, keepdim=True) / denom
        r2 = (1.0 - var_res / var_y.clamp_min(1e-6)).clamp(0.0, 1.0)
        resid_std = var_res.sqrt().clamp_max(5.0)

        # Recent out-of-sample reliability: fit strictly on the earlier part of the window
        # and evaluate R^2 on the most recent tail (in [-1, 1]; negative signals regime break).
        oos_r2 = torch.zeros_like(r2)
        if w >= 8:
            val_len = max(2, min(w // 4, 64))
            tr_len = w - val_len
            y_obs_tr, y_obs_val = y_obs[:, :tr_len], y_obs[:, tr_len:]
            x_obs_tr, x_obs_val = x_obs[:, :tr_len], x_obs[:, tr_len:]
            tr_has_hist = x_obs_tr.any(dim=1)
            usable_tr = usable & tr_has_hist
            beta_tr, dy_mean_tr, dx_mean_tr, _, _ = self._fit_ridge(
                dy[:, :tr_len],
                dx[:, :tr_len],
                y_obs_tr,
                x_obs_tr,
                usable_tr,
                eye,
            )
            wy_val = y_obs_val.float()
            val_count = wy_val.sum(dim=1, keepdim=True)
            tr_count = y_obs_tr.float().sum(dim=1, keepdim=True)
            val_denom = val_count.clamp_min(1.0)
            dy_val = (dy[:, tr_len:] - dy_mean_tr) * wy_val
            wx_val = (y_obs_val[..., None] & x_obs_val & usable_tr[:, None, :]).float()
            dx_val = (dx[:, tr_len:] - dx_mean_tr) * wx_val
            dy_val_hat = torch.bmm(dx_val, beta_tr.unsqueeze(-1)).squeeze(-1) * wy_val
            mse_base = dy_val.square().sum(dim=1, keepdim=True) / val_denom
            mse_pred = ((dy_val - dy_val_hat) * wy_val).square().sum(
                dim=1, keepdim=True
            ) / val_denom
            valid_oos = (tr_count >= 2.0) & (val_count >= 2.0) & (mse_base > 1e-6)
            raw_oos = (1.0 - mse_pred / mse_base.clamp_min(1e-6)).clamp(-1.0, 1.0)
            oos_r2 = torch.where(valid_oos, raw_oos, oos_r2)

        fut_mask = of.transpose(1, 2) & usable[:, None]
        has_fut = fut_mask.any(dim=-1, keepdim=True)
        dxf_c = (df_cov.transpose(1, 2) - dx_mean).masked_fill(~fut_mask, 0.0)
        delta = (dxf_c * beta[:, None]).sum(dim=-1, keepdim=True).clamp(-10.0, 10.0)
        delta = delta.masked_fill(~has_fut, 0.0)
        return delta, r2, resid_std, oos_r2, beta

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
            w_max = min(t_len, max(self.windows))
            th = context[:, -w_max:, 0].float()
            tf = queries[..., 0].float()
            xh = x[:, :, t_len - w_max : t_len, 0].float()
            oh = observed[:, :, t_len - w_max : t_len]
            xf = x[:, 1:, t_len:, 0].float()
            of = observed[:, 1:, t_len:]

            base_h, base_f = self._harmonic_baselines(xh, oh, th, tf)
            dh = xh - base_h
            df_cov = xf - base_f[:, 1:]

            c = x.size(1) - 1
            eye = torch.eye(c, device=x.device, dtype=torch.float32)
            has_fut_any = of.any(dim=-1)
            global_usable = oh[:, 1:].any(dim=-1) & has_fut_any
            has_fut = (of.transpose(1, 2) & global_usable[:, None]).any(
                dim=-1, keepdim=True
            )

            deltas: list[torch.Tensor] = []
            betas: list[torch.Tensor] = []
            feat_parts: list[torch.Tensor] = []
            for win in self.windows:
                w = min(w_max, win)
                delta, r2, resid_std, oos_r2, beta = self._scale_summary(
                    dh[:, :, -w:],
                    oh[:, :, -w:],
                    df_cov,
                    of,
                    has_fut_any,
                    eye,
                )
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

            # Pairwise cross-window disagreements (signed delta, |delta|, and 1 - cos(beta)).
            n_scales = len(self.windows)
            for i in range(n_scales):
                for j in range(i + 1, n_scales):
                    diff = (deltas[i] - deltas[j]).clamp(-10.0, 10.0)
                    norm_i = betas[i].norm(dim=-1, keepdim=True)
                    norm_j = betas[j].norm(dim=-1, keepdim=True)
                    both = (norm_i > 1e-6) & (norm_j > 1e-6)
                    cos_ij = (
                        (betas[i] * betas[j]).sum(dim=-1, keepdim=True)
                        / (norm_i * norm_j).clamp_min(1e-8)
                    ).clamp(-1.0, 1.0)
                    beta_disagree = torch.where(
                        both, 1.0 - cos_ij, torch.zeros_like(cos_ij)
                    )
                    feat_parts.extend(
                        (
                            diff,
                            diff.abs(),
                            beta_disagree[:, None].expand_as(diff),
                        )
                    )

            feat_parts.append(has_fut.float())
            feats = torch.cat(feat_parts, dim=-1).masked_fill(~has_fut, 0.0)
        return self.proj(feats.to(self.proj[0].weight.dtype))
