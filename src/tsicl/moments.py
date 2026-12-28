"""Joint Gabor coordinates. Remove strong periodic modes before mixing channels."""

import torch
from torch import nn


class GaborMoments(nn.Module):
    """Mix known drivers into the target latent using history-only paired moments.

    Each of three windows contributes eight features for four coordinates.
    Keep the order fixed for the N21Moment checkpoint.
    """

    def __init__(self, d: int, *, phase_interactions: bool = False):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(96, 128, bias=False), nn.SiLU(), nn.Linear(128, d, bias=False)
        )

        self.phase_interactions = phase_interactions
        if phase_interactions:
            # Start with exactly the N21 projection. Append two coordinates
            # per band and history window without changing the common weights.
            layer = self.proj[0]
            layer.weight = nn.Parameter(torch.nn.functional.pad(layer.weight, (0, 24)))
            layer.in_features += 24

    @staticmethod
    def phase(product, w, count, basis, horizon, omega):
        # Dominant non-DC harmonic of the paired moment on each history.
        count = count.expand_as(product[..., :1])
        centered = product - (product * w).sum(-1, True)
        coef = ((centered * w).flatten(1, 2) @ basis.flatten(2)).unflatten(-1, (-1, 2))
        valid = count.flatten(1, 2) * omega > 9
        power = coef.square().sum(-1) * valid
        peak, ix = power.max(-1, True)
        kept = (
            coef
            * torch.zeros_like(power).scatter_(
                -1, ix, peak / (peak + 4 / count.flatten(1, 2).clamp_min(1))
            )[..., None]
        )
        return (2 * kept.flatten(2) @ horizon.flatten(2).transpose(1, 2)).unflatten(
            1, product.shape[1:3]
        )

    @staticmethod
    def interaction(q, key, w, future, known, corr):
        # Two equivariant projections of the other drivers. Exclude self-products.
        out = 0
        for direction in (torch.ones_like(corr), corr):
            d = direction * known
            d = d / d.square().sum(2, True).clamp_min(1).sqrt()

            def others(u):
                z = u * d
                return z.sum(2, True) - z

            pair = q * others(q * (w > 0))
            pair = pair - (pair * w).sum(-1, True)
            coeff = (key * pair * w).sum(-1, True) / (
                (pair.square() * w).sum(-1, True) + 0.25
            )
            out = out + coeff * others(future)
        return 0.5 * future * out

    @staticmethod
    def split(v, mask, steps, n, omega):
        # Six successive damped projections on one Gabor atom per channel.
        # Fit on historical observations only. Rectangular window ending at cutoff.
        phase = steps.float() * omega.float()
        basis = torch.stack((phase.cos(), phase.sin()), -1)
        w = mask[:, :, :n].float()
        mass = w.sum(-1, True).clamp_min(1)
        w = w / mass
        flat = basis.flatten(2)
        means = (v[:, :, :n] * w).sum(-1, True)
        residual = (v - means) * mask
        for _ in range(6):
            pair = ((residual[:, :, :n] * w) @ flat[:, :n]).unflatten(-1, (-1, 2))
            power = pair.square().sum(-1)
            eligible = omega[None, None, :] * mass > 9
            ix = (power * eligible).argmax(-1)
            vec = pair.gather(2, ix[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
            atom = (
                basis.transpose(1, 2).gather(
                    1, ix[..., None, None].expand(-1, -1, v.size(-1), 2)
                )
                * vec[:, :, None]
            ).sum(-1)
            atom = atom - (atom[:, :, :n] * w).sum(-1, True)
            norm = (atom[:, :, :n].square() * w).sum(-1, True)
            energy = vec.square().sum(-1, True)
            strength = energy / (norm + 0.07 * energy + 1e-6)
            strength *= eligible.gather(2, ix[..., None])
            residual = (residual - atom * strength.clamp_max(3)) * mask
        smooth = v - residual
        # Orthogonal Haar rotation treats trend and detail symmetrically.
        return torch.stack(
            (
                residual,
                smooth,
                (smooth + residual) * 0.70710678,
                (smooth - residual) * 0.70710678,
            ),
            1,
        )

    @torch.no_grad()
    def features(self, x, mask, context, queries, omega):
        n = context.size(1)
        v = x[..., 0].float().clamp(-5, 5) * mask
        f = self.split(v, mask, torch.cat((context, queries), 1), n, omega)
        # Shared signed attention across channels in each band. Suppress redundant
        # channels using squared coherence, without a fitted forecast head.
        m = mask[:, None, 1:, :n] & mask[:, None, :1, :n]
        a = f[:, :, 1:]
        y = f[:, :, :1, :n]
        known = mask[:, None, 1:, n:].any(-1, True)
        out = []
        extra = []
        if self.phase_interactions:
            theta = torch.cat((context, queries), 1).float() * omega.float()
            basis = torch.stack((theta.cos(), theta.sin()), -1)
        for width in (48, 256, 2048):
            w = m[..., -width:].float()
            count = w.sum(-1, True)
            w = w / count.clamp_min(1)

            def center(z, w=w, width=width):
                h = z[..., :n][..., -width:]
                mu = (w * h).sum(-1, True)
                sd = ((w * (h - mu).square()).sum(-1, True) + 0.006).sqrt()
                return (h - mu) / sd, mu, sd

            q, mu, sd = center(a)
            key, _, scale = center(y)
            corr = (q * key * w).sum(-1, True) * count / (count + 3)
            future = ((a[..., n:] - mu) / sd).clamp(-6, 6)
            z = q * w.sqrt() * known
            gram = z @ z.transpose(-1, -2)
            # Soft redundancy count in channel space. A duplicate shares
            # its weight with the original. No inverse or iterative solve.
            redundancy = (gram.square() * known.transpose(-1, -2)).sum(-1, True)
            signed = corr * known / redundancy.clamp_min(1.0)
            # Joint linear and quadratic statistics, all computed on history.
            # When a driver takes two values, the second mixed moment describes
            # how conditional dispersion changes between its two states.
            sq = key.square()
            second = (sq * w).sum(-1, True)
            delta = (w * q * sq).sum(-1, True) * count / (count + 3)
            spread = (second + delta * future - (corr * future).square()).clamp(0, 9)
            out.extend(
                (
                    future * signed * scale,
                    future * corr * scale,
                    future,
                    spread * scale,
                    corr.expand_as(future),
                    delta.expand_as(future),
                    scale.expand_as(future),
                    sd.expand_as(future),
                )
            )
            if self.phase_interactions:
                driver = future * mask[:, None, 1:, n:]
                phase = driver * self.phase(
                    q * key, w, count, basis[:, :n][:, -width:], basis[:, n:], omega
                )
                cross = (
                    self.interaction(q, key, w, driver, known, corr)
                    * count
                    / (count + 8)
                )
                extra.extend((phase.clamp(-6, 6) * scale, cross.clamp(-6, 6) * scale))
        return (torch.cat(out + extra, 1) * mask[:, None, 1:, n:]).permute(0, 2, 3, 1)

    def forward(self, x, mask, context, queries, omega):
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = self.features(x, mask, context, queries, omega)
        count = mask[:, 1:, context.size(1) :].sum(1).clamp_min(1)
        return self.proj(z).sum(1) / count.pow(0.25)[..., None]
