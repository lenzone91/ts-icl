"""Fixed-budget lag search over the shared pre-Gabor history."""

import torch
from torch import nn
from torch.nn import functional as F


class LagMemory(nn.Module):
    """Two learned similarity scores read past target windows into the quantile decoder."""

    def __init__(
        self,
        width: int,
        d_model: int,
        *,
        full_range: bool = False,
        multi_lag: bool = False,
        spike_head: bool = False,
    ):
        super().__init__()
        self.full_range = bool(full_range)
        self.multi_lag = bool(multi_lag)
        self.spike_head = bool(spike_head)
        self.trace = nn.Linear(width, 1, bias=False)
        self.keys = nn.Sequential(
            nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 2, bias=False)
        )
        self.scale = nn.Parameter(torch.full((2,), 20.0))
        self.bias = nn.Parameter(torch.full((2,), -15.0))
        self.output = nn.Linear(6, d_model, bias=False)
        nn.init.zeros_(self.output.weight)

    def select(self, tokens, seen, h):
        """Return historical lags and their joint weights for both heads."""
        b, n = seen.shape
        # Exclude future covariates and mask any triplet spanning a missing target.
        trace = self.trace(tokens[:, :n]).squeeze(-1).float()
        u = F.pad(trace[:, None], (1, 1), mode="replicate")[:, 0].unfold(1, 3, 1)
        ok = F.pad(seen, (1, 1), value=True).unfold(1, 3, 1).all(-1)
        u = (u - u.mean(-1, keepdim=True)) * ok[..., None]
        u = u * (u.square().mean((1, 2), keepdim=True) + 1e-8).rsqrt()
        z = self.keys(u).float().transpose(1, 2)
        mean = (z * ok[:, None]).sum(-1, keepdim=True) / ok.sum(1).clamp_min(1)[
            :, None, None
        ]
        z = (z - mean) * ok[:, None]
        # At most 64 votes per lag. A zero-logit alternative lets both heads abstain.
        peak = z[..., n // 2 :].abs().topk(32, sorted=False).indices + n // 2
        fixed = torch.linspace(n // 2, n - 1, 32, device=z.device).long()
        idx = torch.cat((peak, fixed.expand(b, 2, -1)), 2)
        q = z.gather(2, idx)[..., None]
        if self.multi_lag:
            lags = torch.arange(2, n - 15, device=z.device)
            past_idx = idx[..., None] - lags
            v = past_idx >= 0
            cnt = v.sum(2)
            past = z.gather(2, past_idx.clamp_min(0).flatten(2)).view(b, 2, 64, -1)
            qv = q * v
            pv = past * v
            corr = (
                2
                * (qv * pv).sum(2)
                / (qv.square().sum(2) + pv.square().sum(2)).clamp_min(1e-5)
            )
            corr = corr * (cnt.float() / (cnt.float() + 16.0))
            scores = corr * self.scale[None, :, None] + self.bias[None, :, None]
            scores = scores.masked_fill(cnt < 16, -1e4)
        elif self.full_range:
            lags = torch.arange(h, n - 3, device=z.device)
            past_idx = idx[..., None] - lags
            v = past_idx >= 0
            past = z.gather(2, past_idx.clamp_min(0).flatten(2)).view(b, 2, 64, -1)
            qv = q * v
            pv = past * v
            corr = (
                2
                * (qv * pv).sum(2)
                / (qv.square().sum(2) + pv.square().sum(2)).clamp_min(1e-5)
            )
            scores = corr * self.scale[None, :, None] + self.bias[None, :, None]
            scores = scores.masked_fill(v.sum(2) < 4, -1e4)
        else:
            lags = torch.arange(h, n // 2 + 1, device=z.device)
            past = z.gather(2, (idx[..., None] - lags).flatten(2)).view(b, 2, 64, -1)
            if self.spike_head:
                q0, p0 = q[:, :1], past[:, :1]
                c0 = (
                    2
                    * (q0 * p0).sum(2)
                    / (q0.square().sum(2) + p0.square().sum(2)).clamp_min(1e-5)
                )
                q1, p1 = q[:, 1:], past[:, 1:]
                wv = q1.square()
                c1 = (
                    2
                    * (wv * q1 * p1).sum(2)
                    / (wv * (q1.square() + p1.square())).sum(2).clamp_min(1e-5)
                )
                corr = torch.cat((c0, c1), dim=1)
            else:
                corr = (
                    2
                    * (q * past).sum(2)
                    / (q.square().sum(2) + past.square().sum(2)).clamp_min(1e-5)
                )
            scores = corr * self.scale[None, :, None] + self.bias[None, :, None]
        val, ind = scores.topk(min(16, lags.numel()), dim=2)
        weights = F.pad(val.flatten(1), (0, 1)).softmax(1)[:, :-1].view_as(val)

        return lags[ind], weights

    def forward(self, tokens, target, seen, context, queries):
        b, n = target.shape
        h = queries.size(1)
        if self.multi_lag:
            if n < 64:
                return tokens.new_zeros(b, h, self.output.out_features)
        else:
            min_limit = (n - 4) if self.full_range else (n // 2)
            if n < 64 or min_limit < h:
                return tokens.new_zeros(b, h, self.output.out_features)
        selected, weights = self.select(tokens, seen, h)
        # Query coordinates are relative to the last historical point. A lag
        # of p at query +1 reads history[-p], independently of query ordering.
        step = queries[..., 0].round()
        if self.multi_lag:
            rem = ((step.long()[:, None, None, :] - 1) % selected[..., None]) + 1
            pos = n - 1 + rem - selected[..., None]
        else:
            pos = n - 1 + step.long()[:, None, None] - selected[..., None]
        flat = pos.clamp(0, n - 1).flatten(1)
        y = target.gather(1, flat).view_as(pos).float()
        valid = seen.gather(1, flat).view_as(pos) & (pos >= 0) & (pos < n)
        regular = ((context[..., 0].diff() - 1).abs() < 1e-4).all(1)
        valid = (
            valid
            & regular[:, None, None, None]
            & ((queries[..., 0] - step).abs() < 1e-4)[:, None, None]
        )
        w = weights[..., None] * valid
        stats = torch.cat(((w * y).sum(2), (w * y.square()).sum(2), w.sum(2)), 1)
        return self.output(stats.transpose(1, 2))
