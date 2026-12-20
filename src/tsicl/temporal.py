"""History-relative time coordinates and periodic representations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .layers import safe_key_mask


class TimeGrid:
    @staticmethod
    def validate(context, combined, covariate_coords, covariates):
        """The combined grid must start with the actual history, even for interleaved queries."""
        length = context.shape[1]
        if not torch.isfinite(combined).all() or not torch.equal(
            context, combined[:, :length]
        ):
            raise ValueError("query_coords must be finite and start with coords_c.")
        if (context[:, 1:] < context[:, :-1]).any():
            raise ValueError("Context timestamps must be chronological.")
        if covariate_coords is not None:
            expected = (
                combined
                if covariates is not None and covariates.shape[2] > length
                else context
            )
            if (
                covariates is None
                or covariate_coords.shape != expected.shape
                or not torch.equal(covariate_coords, expected)
            ):
                raise ValueError(
                    "Covariate coordinates must align with the target and forecast grid."
                )

    @staticmethod
    def from_coords(
        context: torch.Tensor, queries: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Measure both grids in median history steps from the cutoff."""
        # Preserve small intervals at Unix-scale offsets until after normalization.
        context, queries = context.double(), queries.double()
        end = context.amax(dim=1, keepdim=True)
        if context.shape[1] > 1:
            gaps = context.diff(dim=1).abs().clamp_min(1e-7)
            step = gaps.median(dim=1, keepdim=True).values
        else:
            step = torch.ones_like(end)
        return ((context - end) / step).float(), ((queries - end) / step).float()


# Priority matters for small banks. Daily, weekly and annual cycles come first.
_CALENDAR_PERIODS = (
    24.0,
    7.0,
    168.0,
    365.0,
    12.0,
    96.0,
    52.0,
    48.0,
    336.0,
    6.0,
    84.0,
    8.0,
    14.0,
    28.0,
    4.0,
    56.0,
    42.0,
    33.6,
    32.0,
    30.0,
    21.0,
    16.0,
    4.8,
    3.5,
    2.3333,
)


def _gabor_periods(
    count: int, low: float, high: float, include_max: bool
) -> torch.Tensor:
    """Reserve calendar periods, then bisect the largest remaining log-frequency gaps."""
    calendar = [p for p in _CALENDAR_PERIODS if low < p < high]
    # The upper endpoint can belong to the next bank. Keep it as a boundary
    # during subdivision so the last interval still receives its fair share.
    size = count if include_max else count + 1
    periods = sorted([low, high, *calendar[: size - 2]])
    while len(periods) < size:
        left, right = max(zip(periods, periods[1:]), key=lambda pair: pair[1] / pair[0])
        periods.append(math.sqrt(left * right))
        periods.sort()
    return torch.tensor(periods[:count], dtype=torch.float32)


SpectralState = tuple[torch.Tensor, torch.Tensor]


class GatedCausalGaborBank(nn.Module):
    """Unified causal time-frequency Gabor encoder with multi-scale anchors, future slots and harmonic decoder."""

    def __init__(
        self,
        d_model: int,
        num_latents: int = 64,
        min_period: float = 2.0,
        max_period: float = 2048.0,
        split_period: float = 36.0,
        init_q_high: float = 8.0,
        init_q_low: float = 5.0,
        include_max: bool = True,
        num_blocks: int = 32,
        recent_window: int = 256,
        grid_dim: int = 128,
        axial_heads: int = 4,
    ) -> None:
        super().__init__()
        self.M = num_latents
        self.d_model = d_model
        self.num_blocks = num_blocks
        self.n_fut = max(1, num_blocks // 4) if num_blocks >= 4 else 0
        self.n_hist = num_blocks - self.n_fut
        self.n_global = self.n_hist // 2
        self.n_recent = self.n_hist - self.n_global
        self.recent_window = recent_window
        self.d_grid = min(d_model, grid_dim)
        self.axial_heads = axial_heads if self.d_grid % axial_heads == 0 else 1

        if min_period < split_period < max_period and num_latents >= 4:
            half = num_latents // 2
            periods = torch.cat(
                (
                    _gabor_periods(half, min_period, split_period, False),
                    _gabor_periods(
                        num_latents - half, split_period, max_period, include_max
                    ),
                )
            )
            init_q = torch.where(periods < split_period, init_q_high, init_q_low)
        else:
            periods = _gabor_periods(num_latents, min_period, max_period, include_max)
            init_q = torch.full((num_latents,), init_q_high)

        omega = (2.0 * math.pi) / periods
        self.register_buffer("omega", omega, persistent=True)
        if num_latents > 1:
            gaps = (omega[:-1] - omega[1:]).abs()
            left = torch.cat([gaps[:1], gaps])
            right = torch.cat([gaps, gaps[-1:]])
            max_dw = 0.5 * torch.minimum(left, right)
        else:
            max_dw = 0.05 * omega
        self.register_buffer("max_dw", max_dw, persistent=True)
        self.raw_q = nn.Parameter(init_q.log())

        self.in_norm = nn.LayerNorm(d_model)

        # Time-frequency grid encoder (anchor-recentered quadratures + local means + invariants).
        self.compress = nn.Linear(d_model, self.d_grid, bias=False)
        self.cell = nn.Sequential(
            nn.Linear(3 * self.d_grid + 4, self.d_grid),
            nn.LayerNorm(self.d_grid),
            nn.GELU(),
        )
        self.time_emb = nn.Linear(2, self.d_grid)
        self.freq_emb = nn.Linear(1, self.d_grid)
        self.kv = nn.Linear(self.d_grid, 2 * self.d_grid, bias=False)
        self.q_time = nn.Parameter(torch.randn(self.n_hist, self.d_grid) * 0.1)
        self.q_freq = nn.Parameter(torch.randn(num_latents, self.d_grid) * 0.1)
        # Non-decaying uniform block statistics (mean + peak) for historical blocks (D2) and future bins (A1).
        self.box_proj = nn.Linear(2 * self.d_grid, self.d_grid)
        if self.n_fut > 0:
            self.q_fut = nn.Parameter(torch.randn(self.n_fut, self.d_grid) * 0.1)
            self.fut_box_proj = nn.Linear(2 * self.d_grid, self.d_grid)
        self.out_proj = nn.Linear(self.d_grid, d_model)

        # Full-rank cutoff spectral projection for harmonic decoding and spectral latents.
        self.in_proj = nn.Linear(d_model, d_model, bias=False)
        self.pair_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.out_norm = nn.LayerNorm(d_model)

        self.gate_head = nn.Linear(d_model, 1)
        nn.init.constant_(self.gate_head.bias, -2.5)
        self.delta_pair = nn.Linear(d_model, 2 * d_model, bias=False)
        nn.init.normal_(self.delta_pair.weight, std=0.01)
        self.freq_shift_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.freq_shift_head.weight)
        nn.init.zeros_(self.freq_shift_head.bias)
        self.decay_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.decay_head.weight)
        nn.init.constant_(self.decay_head.bias, -4.0)
        self.dec_scale = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _quadrature_dt(t_step: torch.Tensor) -> torch.Tensor:
        if t_step.shape[1] <= 1:
            return torch.ones_like(t_step)
        diffs = (t_step[:, 1:] - t_step[:, :-1]).abs().clamp(min=1e-4)
        left = torch.cat([diffs[:, :1], diffs], dim=1)
        right = torch.cat([diffs, diffs[:, -1:]], dim=1)
        return (0.5 * (left + right)).clamp(0.1, 10.0)

    @staticmethod
    def _per_channel_quadrature_dt(
        t_step: torch.Tensor, seen: torch.Tensor
    ) -> torch.Tensor:
        """Trapezoidal quadrature over each channel's own valid observations.

        Matches `_quadrature_dt` on complete grids while remaining strictly invariant
        to inserting unobserved (padding) timestamps into the shared grid.
        """
        t = t_step[..., 0].float()
        obs = seen.bool()
        if t.size(1) <= 1:
            return obs.float().unsqueeze(-1).to(t_step.dtype)
        neg_inf = torch.full_like(t, float("-inf"))
        pos_inf = torch.full_like(t, float("inf"))
        prev_t = torch.cummax(torch.where(obs, t, neg_inf), dim=1).values
        prev_t = torch.cat((neg_inf[:, :1], prev_t[:, :-1]), dim=1)
        next_t = torch.cummin(torch.where(obs, t, pos_inf).flip(1), dim=1).values.flip(
            1
        )
        next_t = torch.cat((next_t[:, 1:], pos_inf[:, :1]), dim=1)
        has_prev = torch.isfinite(prev_t)
        has_next = torch.isfinite(next_t)
        left = (t - prev_t).abs().clamp(min=1e-4)
        right = (next_t - t).abs().clamp(min=1e-4)
        dt = torch.where(
            has_prev & has_next,
            0.5 * (left + right),
            torch.where(
                has_prev, left, torch.where(has_next, right, torch.ones_like(t))
            ),
        )
        return (dt.clamp(0.1, 10.0) * obs.float()).unsqueeze(-1).to(t_step.dtype)

    @staticmethod
    def _time_features(anchors: torch.Tensor) -> torch.Tensor:
        """Signed linear + log-compressed coordinates supporting both past (<= 0) and future (> 0)."""
        a = anchors.float()
        return torch.cat((a / 8192.0, a.sign() * torch.log1p(a.abs()) / 9.0), dim=-1)

    @staticmethod
    def _recenter_phase(
        c_global: torch.Tensor,
        s_global: torch.Tensor,
        t_anchors: torch.Tensor,
        omega: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate global (t = 0) quadratures into each anchor's local frame (t - t_anchor)."""
        phase = t_anchors.unsqueeze(2) * omega.view(1, 1, -1, 1)
        cos_a = phase.cos()
        sin_a = phase.sin()
        c_loc = c_global * cos_a + s_global * sin_a
        s_loc = s_global * cos_a - c_global * sin_a
        return c_loc, s_loc

    @staticmethod
    def _cell_invariants(
        c_global: torch.Tensor,
        s_global: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute causal phase-invariant amplitude, SNR and consecutive phase coherence."""
        amp = (
            c_global.pow(2).mean(dim=-1) + s_global.pow(2).mean(dim=-1) + 1e-8
        ).sqrt()
        amp = amp.masked_fill(~valid, 0.0)
        snr = (amp / amp.mean(dim=2, keepdim=True).clamp(min=1e-4)).masked_fill(
            ~valid, 0.0
        )

        if c_global.size(1) > 1:
            re_dot = (
                c_global[:, 1:] * c_global[:, :-1] + s_global[:, 1:] * s_global[:, :-1]
            ).mean(dim=-1)
            im_dot = (
                s_global[:, 1:] * c_global[:, :-1] - c_global[:, 1:] * s_global[:, :-1]
            ).mean(dim=-1)
            coh_denom = (amp[:, 1:] * amp[:, :-1]).clamp(min=1e-6)
            pair_valid = valid[:, 1:] & valid[:, :-1]
            coh_cos = (
                (re_dot / coh_denom).clamp(-1.0, 1.0).masked_fill(~pair_valid, 0.0)
            )
            coh_sin = (
                (im_dot / coh_denom).clamp(-1.0, 1.0).masked_fill(~pair_valid, 0.0)
            )
            zeros = torch.zeros_like(amp[:, :1])
            coh_cos = torch.cat((zeros, coh_cos), dim=1)
            coh_sin = torch.cat((zeros, coh_sin), dim=1)
        else:
            coh_cos = torch.zeros_like(amp)
            coh_sin = torch.zeros_like(amp)

        return torch.stack(
            (torch.log1p(amp), torch.log1p(snr), coh_cos, coh_sin), dim=-1
        )

    def _segment_blocks(
        self,
        h_seg: torch.Tensor,
        t_seg: torch.Tensor,
        dt_seg: torch.Tensor,
        omega: torch.Tensor,
        tau: torch.Tensor,
        n_blk: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Compute local exponential Gabor block sums, anchors, and uniform block mean/peak."""
        bk, seg_total, d_model = h_seg.shape
        seg = math.ceil(seg_total / n_blk)
        pad = n_blk * seg - seg_total

        t_eff = t_seg.clamp_max(0.0)
        if pad > 0:
            t_seg = torch.cat([t_seg[:, :1].expand(bk, pad, 1), t_seg], dim=1)
            t_eff = torch.cat([t_eff[:, :1].expand(bk, pad, 1), t_eff], dim=1)
            dt_seg = torch.nn.functional.pad(dt_seg, (0, 0, pad, 0))
            h_seg = torch.nn.functional.pad(h_seg, (0, 0, pad, 0))

        t_blk = t_seg.reshape(bk, n_blk, seg, 1)
        t_eff_blk = t_eff.reshape(bk, n_blk, seg, 1)
        dt_blk = dt_seg.reshape(bk, n_blk, seg, 1)
        h_blk_4d = h_seg.reshape(bk, n_blk, seg, d_model)
        h_blk = h_blk_4d.reshape(bk * n_blk, seg, d_model)

        # Non-decaying uniform block statistics (D2): every observation in the block gets weight 1.
        obs_blk = (dt_blk > 0).to(h_seg.dtype)
        obs_sum = obs_blk.sum(dim=2)
        masked_h = h_blk_4d * obs_blk
        box_mean = (masked_h.sum(dim=2) / obs_sum.clamp(min=1.0)).float()
        box_peak = masked_h.abs().amax(dim=2).float()
        box_valid = obs_sum.squeeze(-1) > 0

        # Local reference per block (<= 0); guarantees non-positive exponent inside each block.
        t_end = t_eff_blk.amax(dim=2, keepdim=True)  # (BK, n_blk, 1, 1)
        tau_b = tau.view(1, 1, 1, self.M)
        omega_b = omega.view(1, 1, 1, self.M)

        w_loc = ((t_eff_blk - t_end) / tau_b).clamp(min=-30.0, max=0.0).exp() * dt_blk
        angles = t_blk * omega_b
        cos_loc = angles.cos() * w_loc
        sin_loc = angles.sin() * w_loc

        weights_blk = torch.cat(
            (
                cos_loc.transpose(2, 3),
                sin_loc.transpose(2, 3),
                w_loc.transpose(2, 3),
            ),
            dim=2,
        ).reshape(bk * n_blk, 3 * self.M, seg)
        proj_blk = (
            torch.bmm(weights_blk.to(h_seg.dtype), h_blk)
            .float()
            .view(bk, n_blk, 3, self.M, d_model)
        )
        stats_blk = torch.stack(
            (w_loc.sum(dim=2), cos_loc.sum(dim=2), sin_loc.sum(dim=2)), dim=2
        )
        return proj_blk, stats_blk, t_end, box_mean, box_peak, box_valid

    def _causal_block_projections(
        self,
        h: torch.Tensor,
        t_f: torch.Tensor,
        dt_w: torch.Tensor,
        omega: torch.Tensor,
        tau: torch.Tensor,
        history_length: int | None = None,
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
        """Exact causal exponential Gabor projections at `n_hist` multi-scale anchors via semigroup scan.

        Historical observations `[:history_length]` are partitioned into `n_hist` disjoint, contiguous
        segments: for long histories (`hist_len * n_recent > recent_window * n_hist`), `n_global` blocks
        cover `[:hist_len - recent_window]` and `n_recent` fine blocks cover the recent tail so high
        frequencies have dense anchor coverage near `t = 0` without double-counting any observation.
        Future observations `[history_length:]` are never folded into the historical anchors.
        """
        bk, total_len, d_model = h.shape
        hist_len = (
            total_len if history_length is None else min(history_length, total_len)
        )

        h_hist = h[:, :hist_len]
        t_hist = t_f[:, :hist_len]
        dt_hist = dt_w[:, :hist_len]

        n_blk = self.n_hist
        use_multiscale = (
            self.n_global > 0
            and self.n_recent > 0
            and hist_len * self.n_recent > self.recent_window * n_blk
        )
        if use_multiscale:
            split = hist_len - self.recent_window
            g_parts = self._segment_blocks(
                h_hist[:, :split],
                t_hist[:, :split],
                dt_hist[:, :split],
                omega,
                tau,
                self.n_global,
            )
            r_parts = self._segment_blocks(
                h_hist[:, split:],
                t_hist[:, split:],
                dt_hist[:, split:],
                omega,
                tau,
                self.n_recent,
            )
            proj_blk, stats_blk, t_end, box_mean, box_peak, box_valid = (
                torch.cat((g, r), dim=1) for g, r in zip(g_parts, r_parts)
            )
        else:
            proj_blk, stats_blk, t_end, box_mean, box_peak, box_valid = (
                self._segment_blocks(h_hist, t_hist, dt_hist, omega, tau, n_blk)
            )

        # Semigroup transition matrix A[k, b] = exp((t_end[b] - t_end[k]) / tau) for b <= k, else 0.
        t_anchors = t_end.squeeze(2)  # (BK, n_hist, 1)
        dt_anchors = (
            t_anchors[:, None, :, :] - t_anchors[:, :, None, :]
        )  # (BK, B_k, B_b, 1)
        causal_mask = torch.tril(
            torch.ones(n_blk, n_blk, device=h.device, dtype=torch.bool)
        )
        decay = (
            (dt_anchors.clamp_max(0.0) / tau.view(1, 1, 1, self.M))
            .clamp(min=-30.0)
            .exp()
        )
        decay = decay * causal_mask.view(1, n_blk, n_blk, 1)

        # Compose disjoint block sums into exact causal windows across all n_hist anchors.
        decay_m = decay.permute(0, 3, 1, 2).reshape(bk * self.M, n_blk, n_blk)
        proj_m = proj_blk.permute(0, 3, 1, 2, 4).reshape(
            bk * self.M, n_blk, 3 * d_model
        )
        comp_proj = (
            torch.bmm(decay_m, proj_m)
            .view(bk, self.M, n_blk, 3, d_model)
            .permute(0, 2, 1, 3, 4)
        )

        stats_m = stats_blk.permute(0, 3, 1, 2).reshape(bk * self.M, n_blk, 3)
        comp_stats = (
            torch.bmm(decay_m, stats_m).view(bk, self.M, n_blk, 3).permute(0, 2, 1, 3)
        )

        denom = comp_stats[..., 0:1].clamp(min=1e-6)
        cos_mean = comp_stats[..., 1:2] / denom
        sin_mean = comp_stats[..., 2:3] / denom

        c_sum = comp_proj[:, :, :, 0, :]
        s_sum = comp_proj[:, :, :, 1, :]
        h_sum = comp_proj[:, :, :, 2, :]

        c_all = 2.0 * (c_sum - cos_mean * h_sum) / denom
        s_all = 2.0 * (s_sum - sin_mean * h_sum) / denom
        mu_all = h_sum / denom
        valid = comp_stats[..., 0] > 0
        return c_all, s_all, mu_all, t_anchors, valid, box_mean, box_peak, box_valid

    def _cutoff_projection(
        self,
        h_hist: torch.Tensor,
        t_hist: torch.Tensor,
        dt_hist: torch.Tensor,
        omega: torch.Tensor,
        tau: torch.Tensor,
        t_end_last: torch.Tensor,
    ) -> SpectralState:
        """Exact full-rank (d_model) causal Gabor projection at the historical cutoff anchor (t = 0)."""
        bk, _, d_model = h_hist.shape
        w = ((t_hist.clamp_max(0.0) - t_end_last) / tau).clamp(
            min=-30.0, max=0.0
        ).exp() * dt_hist
        angles = t_hist * omega
        cos_w = angles.cos() * w
        sin_w = angles.sin() * w
        weights = torch.cat(
            (cos_w.transpose(1, 2), sin_w.transpose(1, 2), w.transpose(1, 2)),
            dim=1,
        )  # (BK, 3*M, T_hist)
        proj = (
            torch.bmm(weights.to(h_hist.dtype), h_hist)
            .float()
            .view(bk, 3, self.M, d_model)
        )
        denom = w.sum(dim=1).clamp(min=1e-6).unsqueeze(-1)
        cos_mean = cos_w.sum(dim=1).unsqueeze(-1) / denom
        sin_mean = sin_w.sum(dim=1).unsqueeze(-1) / denom
        # Solve the regularized 2x2 covariance system in FP32, even with missing samples.
        x, y = angles.cos(), angles.sin()

        def mean(z):
            return z.sum(dim=1).unsqueeze(-1) / denom

        xx = (mean(cos_w * x) - cos_mean.square()).clamp_min(0) + 0.05
        yy = (mean(sin_w * y) - sin_mean.square()).clamp_min(0) + 0.05
        xy = mean(cos_w * y) - cos_mean * sin_mean
        cx = (proj[:, 0] - cos_mean * proj[:, 2]) / denom
        cy = (proj[:, 1] - sin_mean * proj[:, 2]) / denom
        det = (xx * yy - xy.square()).clamp_min(0.05**2)
        c_0 = (yy * cx - xy * cy) / det
        s_0 = (xx * cy - xy * cx) / det
        c_raw, s_raw = (
            self.in_proj(torch.cat((c_0, s_0), dim=1).to(h_hist.dtype))
            .float()
            .chunk(2, dim=1)
        )
        return c_raw, s_raw

    def _encode_future_anchors(
        self,
        h_grid: torch.Tensor,
        t_f: torch.Tensor,
        w_f: torch.Tensor,
        hist_len: int,
        query_steps: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `n_fut` aligned future anchor tokens on `[q_min, q_max]` (A1).

        Bin coordinates and memberships depend solely on query timestamps, keeping future
        encoding invariant to query permutation and identical between past-only and NaN-padded
        future inputs.
        """
        bk, total_len, d_grid = h_grid.shape
        dtype = h_grid.dtype
        device = h_grid.device
        has_future = total_len > hist_len

        if query_steps is not None:
            q_coords = query_steps.float()
        elif has_future:
            q_coords = t_f[:, hist_len:]
        else:
            q_coords = (
                torch.arange(1, self.n_fut + 1, device=device, dtype=torch.float32)
                .view(1, self.n_fut, 1)
                .expand(bk, -1, -1)
            )

        q_min = q_coords.amin(dim=1, keepdim=True)  # (BK, 1, 1)
        q_max = q_coords.amax(dim=1, keepdim=True)  # (BK, 1, 1)
        centers = (
            torch.arange(self.n_fut, device=device, dtype=torch.float32) + 0.5
        ) / self.n_fut
        fut_anchors = q_min + centers.view(1, self.n_fut, 1) * (
            q_max - q_min
        )  # (BK, n_fut, 1)

        fut_time = self.time_emb(self._time_features(fut_anchors).to(dtype))
        fut_tokens = fut_time + self.q_fut.to(dtype)

        if has_future:
            h_fut = h_grid[:, hist_len:]
            t_fut = t_f[:, hist_len:]
            obs_fut = (w_f[:, hist_len:] > 0).to(dtype)  # (BK, H, 1)
            span = (q_max - q_min).clamp(min=1e-4)
            pos = ((t_fut - q_min) / span).clamp(0.0, 1.0)
            bin_idx = (pos * self.n_fut).long().clamp(max=self.n_fut - 1)  # (BK, H, 1)

            one_hot = torch.nn.functional.one_hot(bin_idx.squeeze(-1), self.n_fut).to(
                dtype
            )  # (BK, H, n_fut)
            weights_bin = one_hot * obs_fut  # (BK, H, n_fut)
            counts = weights_bin.sum(dim=1)  # (BK, n_fut)
            fut_valid = counts > 0

            fut_mean = torch.bmm(
                weights_bin.transpose(1, 2), h_fut
            ).float() / counts.clamp(min=1.0).unsqueeze(-1)
            masked_abs = h_fut.abs() * obs_fut
            fut_peak = torch.zeros(bk, self.n_fut, d_grid, device=device, dtype=dtype)
            fut_peak = fut_peak.scatter_reduce(
                1, bin_idx.expand(-1, -1, d_grid), masked_abs, reduce="amax"
            ).float()

            fut_box = self.fut_box_proj(
                torch.cat((fut_mean, fut_peak), dim=-1).to(dtype)
            )
            fut_tokens = fut_tokens + fut_box.masked_fill(~fut_valid.unsqueeze(-1), 0.0)

        return fut_tokens, fut_anchors

    def _axial_read(
        self,
        query: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-head cross-attention along one grid axis with safe all-empty row masking."""
        b, n, m, d = k.shape
        has_key = mask.any(dim=-1, keepdim=True)
        safe = safe_key_mask(mask)
        head_dim = d // self.axial_heads
        qh = (
            query.reshape(b * n, 1, self.axial_heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        kh = k.reshape(b * n, m, self.axial_heads, head_dim).transpose(1, 2)
        vh = v.reshape(b * n, m, self.axial_heads, head_dim).transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(
            qh,
            kh,
            vh,
            attn_mask=safe.reshape(b * n, 1, 1, m),
        )
        return out.transpose(1, 2).reshape(b, n, d).masked_fill(~has_key, 0.0)

    def encode(
        self,
        val_tokens: torch.Tensor,
        t_step: torch.Tensor,
        dt_w: torch.Tensor,
        history_length: int | None = None,
        query_steps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, SpectralState]:
        """Encode multi-scale historical, future, and spectral latents from a unified Gabor grid."""
        h_full = self.in_norm(val_tokens)
        h_grid = self.compress(h_full)
        t_f = t_step.float()
        w_f = dt_w.float()
        hist_len = (
            val_tokens.size(1)
            if history_length is None
            else min(history_length, val_tokens.size(1))
        )
        omega = self.omega.float().view(1, 1, self.M)
        period = (2.0 * math.pi) / omega
        tau = (self.raw_q.exp().clamp(2.0, 24.0).view(1, 1, self.M) * period).clamp(
            min=1.0
        )

        c_all, s_all, mu_all, hist_anchors, valid, box_mean, box_peak, box_valid = (
            self._causal_block_projections(h_grid, t_f, w_f, omega, tau, hist_len)
        )
        c_raw, s_raw = self._cutoff_projection(
            h_full[:, :hist_len],
            t_f[:, :hist_len],
            w_f[:, :hist_len],
            omega,
            tau,
            hist_anchors[:, -1:, :],
        )

        c_loc, s_loc = self._recenter_phase(c_all, s_all, hist_anchors, omega)
        invariants = self._cell_invariants(c_all, s_all, valid)

        dtype = val_tokens.dtype
        time = self.time_emb(
            self._time_features(hist_anchors).to(dtype)
        )  # (BK, n_hist, d_grid)
        freq_coords = (torch.log(2.0 * math.pi / self.omega.float()[:, None]) / 8.0).to(
            dtype
        )
        freq = self.freq_emb(freq_coords)  # (M, d_grid)

        cell_in = torch.cat((mu_all, c_loc, s_loc, invariants), dim=-1).to(dtype)
        cells = self.cell(cell_in)
        keys, values = self.kv(cells + time[:, :, None, :] + freq).chunk(2, dim=-1)

        # Non-decaying block context (D2) informs both the temporal query and direct residual.
        box_ctx = self.box_proj(torch.cat((box_mean, box_peak), dim=-1).to(dtype))
        box_ctx = box_ctx.masked_fill(~box_valid.unsqueeze(-1), 0.0)
        temporal = (
            self._axial_read(
                (time + self.q_time.to(dtype) + box_ctx).to(dtype), keys, values, valid
            )
            + box_ctx
        )

        spectral = self._axial_read(
            (freq + self.q_freq.to(dtype)).expand(h_full.size(0), -1, -1),
            keys.transpose(1, 2),
            values.transpose(1, 2),
            valid.transpose(1, 2),
        )

        if self.n_fut > 0:
            fut_tokens, fut_anchors = self._encode_future_anchors(
                h_grid, t_f, w_f, hist_len, query_steps
            )
            temporal_all = torch.cat((temporal, fut_tokens), dim=1)
            anchors = torch.cat((hist_anchors, fut_anchors), dim=1)
        else:
            temporal_all = temporal
            anchors = hist_anchors

        z = self.out_proj(torch.cat((temporal_all, spectral), dim=1))
        z_cutoff = self.pair_proj(torch.cat((c_raw, s_raw), dim=-1).to(dtype))
        z = torch.cat(
            (z[:, : self.num_blocks], z[:, self.num_blocks :] + z_cutoff), dim=1
        )
        z = self.out_norm(z)
        return z, anchors, (c_raw, s_raw)

    def forward(
        self,
        val_tokens: torch.Tensor,
        t_step: torch.Tensor,
        dt_w: torch.Tensor,
        history_length: int | None = None,
        query_steps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, SpectralState]:
        return self.encode(
            val_tokens,
            t_step,
            dt_w,
            history_length=history_length,
            query_steps=query_steps,
        )

    def decode(
        self,
        z_spectral: torch.Tensor,
        raw_state: SpectralState,
        t_step_query: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize gated vector features with frequency detuning and causal damping."""
        _, M, D = z_spectral.shape
        c_raw, s_raw = raw_state

        gate = torch.sigmoid(self.gate_head(z_spectral)).float()
        dcs = self.delta_pair(z_spectral).float()
        dc = 0.5 * torch.tanh(dcs[..., :D])
        ds = 0.5 * torch.tanh(dcs[..., D:])
        c_eff = gate * (c_raw + dc)
        s_eff = gate * (s_raw + ds)

        # Bounded micro-adjustment of frequency within the local grid half-spacing.
        dw = torch.tanh(
            self.freq_shift_head(z_spectral)
        ).float() * self.max_dw.float().view(1, M, 1)
        omega_base = self.omega.float().view(1, 1, M)
        omega_eff = omega_base + dw.transpose(1, 2)

        # Dimensionless damping rate per coherence time tau, initialized near zero.
        decay_rate = 2.0 * torch.sigmoid(self.decay_head(z_spectral)).float()
        period = (2.0 * math.pi) / omega_base
        tau = (self.raw_q.exp().clamp(2.0, 24.0).view(1, 1, M) * period).clamp(min=1.0)
        t_q = t_step_query.float()
        env = (
            (-(t_q.clamp(min=0.0) / tau) * decay_rate.transpose(1, 2))
            .clamp(min=-30.0)
            .exp()
        )

        angles = t_q * omega_eff
        cos_q = angles.cos() * env
        sin_q = angles.sin() * env
        out_feat = torch.bmm(cos_q, c_eff) + torch.bmm(sin_q, s_eff)
        out_feat = (out_feat * (self.dec_scale.float() / math.sqrt(M))).to(
            z_spectral.dtype
        )
        return out_feat
