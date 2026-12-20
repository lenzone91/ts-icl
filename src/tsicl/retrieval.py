"""Attention heads and closed-form innovation ridge over observed history."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _TargetRead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.out = nn.Linear(16, d, bias=False)
        self.value = nn.Linear(d, 16)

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

    def __init__(self, d):
        super().__init__(d)
        self.key = nn.Linear(d, 16)
        self.query = nn.Linear(d, 16)

    def forward(self, q, target, cov, observed, mask):
        length = target.size(1)
        pooled = cov.sum(1) / observed.sum(1).clamp_min(1).unsqueeze(-1)
        if pooled.size(1) > length:
            q = q + pooled[:, length:]
        return self._read(self.query(q), self.key(pooled[:, :length]), target, mask)


class PeriodicRetrieval(_TargetRead):
    """Match past and future phases with a learned weight per period."""

    def __init__(self, d):
        super().__init__(d)
        periods = torch.tensor([2.0, 7.0, 12.0, 24.0, 48.0, 168.0, 365.0, 720.0])
        self.register_buffer("omega", 2 * torch.pi / periods)
        self.weight = nn.Parameter(torch.ones_like(periods))

    def forward(self, target, context, queries, mask):
        phase = torch.cat((context, queries), dim=1).float() * self.omega
        features = torch.cat((phase.sin(), phase.cos()), -1)
        key, query = features.split((context.size(1), queries.size(1)), dim=1)
        return self._read(query * self.weight.repeat(2) * 4, key, target, mask)


class FourierInnovationRidge(nn.Module):
    """Closed-form multivariate ridge on calendar-harmonic innovations."""

    def __init__(
        self,
        d_model: int,
        *,
        window: int = 2048,
        harmonic_lambda: float = 0.05,
        ridge_lambda: float = 0.1,
        use_direct: bool = True,
        use_proj: bool = True,
        usable_only: bool = False,
    ) -> None:
        super().__init__()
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
        self.window = window
        self.harmonic_lambda = harmonic_lambda
        self.ridge_lambda = ridge_lambda
        self.use_direct = use_direct
        self.use_proj = use_proj
        self.usable_only = usable_only
        # Bias-free projection masked by future observation keeps NaN-padded futures
        # strictly identical to past-only inputs.
        if use_proj:
            self.proj: nn.Linear | None = nn.Linear(4, d_model, bias=False)
            nn.init.normal_(self.proj.weight, std=0.01)
        else:
            self.proj = None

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

    def forward(
        self,
        x: torch.Tensor,
        observed: torch.Tensor,
        context: torch.Tensor,
        queries: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        t_len = context.size(1)
        if x.size(1) <= 1 or x.size(2) <= t_len:
            return None, None
        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=x.device.type, enabled=False),
        ):
            w = min(t_len, self.window)
            th = context[:, -w:, 0].float()
            tf = queries[..., 0].float()
            xh = x[:, :, t_len - w : t_len, 0].float()
            oh = observed[:, :, t_len - w : t_len]
            xf = x[:, 1:, t_len:, 0].float()
            of = observed[:, 1:, t_len:]
            has_hist = oh[:, 1:].any(dim=-1)

            base_h, base_f = self._harmonic_baselines(xh, oh, th, tf)
            dh = xh - base_h
            df_cov = xf - base_f[:, 1:]

            y_obs = oh[:, 0]
            x_obs = oh[:, 1:].transpose(1, 2)
            usable = has_hist & of.any(dim=-1) if self.usable_only else has_hist
            if self.usable_only:
                x_obs = x_obs & usable[:, None, :]
            dy = dh[:, 0].masked_fill(~y_obs, 0.0)
            dx = dh[:, 1:].transpose(1, 2).masked_fill(~x_obs, 0.0)

            wy = y_obs.float()
            denom = wy.sum(dim=1, keepdim=True).clamp_min(1.0)
            dy_c = (dy - (dy * wy).sum(dim=1, keepdim=True) / denom) * wy

            wx = (y_obs[..., None] & x_obs).float()
            dx_denom = wx.sum(dim=1, keepdim=True).clamp_min(1.0)
            dx_mean = (dx * wx).sum(dim=1, keepdim=True) / dx_denom
            dx_c = (dx - dx_mean) * wx

            c = dx_c.size(-1)
            gram = torch.bmm(dx_c.transpose(1, 2), dx_c) / denom[..., None]
            rhs = torch.bmm(dx_c.transpose(1, 2), dy_c.unsqueeze(-1)) / denom[..., None]
            eye = torch.eye(c, device=x.device, dtype=torch.float32)
            beta = torch.linalg.solve(gram + self.ridge_lambda * eye, rhs).squeeze(-1)
            beta = beta.masked_fill(~usable, 0.0)

            dy_hat = torch.bmm(dx_c, beta.unsqueeze(-1)).squeeze(-1) * wy
            var_y = dy_c.square().sum(dim=1, keepdim=True) / denom
            var_res = ((dy_c - dy_hat) * wy).square().sum(dim=1, keepdim=True) / denom
            r2 = (1.0 - var_res / var_y.clamp_min(1e-6)).clamp(0.0, 1.0)
            resid_std = var_res.sqrt().clamp_max(5.0)

            fut_mask = of.transpose(1, 2) & usable[:, None]
            has_fut = fut_mask.any(dim=-1, keepdim=True)
            dxf_c = (df_cov.transpose(1, 2) - dx_mean).masked_fill(~fut_mask, 0.0)
            ridge_delta = (dxf_c * beta[:, None]).sum(dim=-1, keepdim=True)
            ridge_delta = ridge_delta.masked_fill(~has_fut, 0.0)

            feats = None
            if self.proj is not None:
                feats = torch.cat(
                    (
                        ridge_delta,
                        r2[:, None].expand_as(ridge_delta),
                        resid_std[:, None].expand_as(ridge_delta),
                        has_fut.float(),
                    ),
                    dim=-1,
                ).masked_fill(~has_fut, 0.0)
        direct_out = ridge_delta if self.use_direct else None
        proj_out = (
            self.proj(feats.to(self.proj.weight.dtype))
            if self.proj is not None and feats is not None
            else None
        )
        return direct_out, proj_out
