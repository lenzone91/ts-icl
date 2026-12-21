"""History-relative time coordinates and periodic representations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, safe_key_mask, signed_time_features


class TimeGrid:
    @staticmethod
    def validate(
        context: torch.Tensor,
        combined: torch.Tensor,
        covariate_coords: torch.Tensor | None,
        covariates: torch.Tensor | None,
    ) -> None:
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
        batch = context.shape[0]
        uniform = batch > 1 and context.stride(0) == 0 and queries.stride(0) == 0
        ctx_in = context[:1] if uniform else context
        qry_in = queries[:1] if uniform else queries

        # Preserve small intervals at Unix-scale offsets until after normalization.
        ctx_d, qry_d = ctx_in.double(), qry_in.double()
        end = ctx_d.amax(dim=1, keepdim=True)
        if ctx_d.shape[1] > 1:
            gaps = ctx_d.diff(dim=1).abs().clamp_min(1e-7)
            step = gaps.median(dim=1, keepdim=True).values
        else:
            step = torch.ones_like(end)
        ctx_out = ((ctx_d - end) / step).float()
        qry_out = ((qry_d - end) / step).float()
        if uniform:
            return ctx_out.expand(batch, -1, -1), qry_out.expand(batch, -1, -1)
        return ctx_out, qry_out


# Priority matters for small banks. Daily, weekly and annual cycles come first.
_CALENDAR_PERIODS = (
    24.0,
    7.0,
    168.0,
    365.0,
    12.0,
    96.0,
    672.0,
    52.0,
    48.0,
    336.0,
    288.0,
    60.0,
    5.0,
    144.0,
    1440.0,
    6.0,
    84.0,
    8.0,
    14.0,
    28.0,
    4.0,
    3.0,
    10.0,
    56.0,
    42.0,
    1008.0,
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
        val_dim: int = 32,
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
        self.d_val = min(self.d_grid, val_dim)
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
        self.register_buffer("period", periods, persistent=False)
        self.register_buffer("freq_coords", torch.log(periods)[:, None] / 8.0, persistent=False)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(self.n_hist, self.n_hist, dtype=torch.bool)),
            persistent=False,
        )
        if self.n_fut > 0:
            self.register_buffer(
                "fut_centers",
                (torch.arange(self.n_fut, dtype=torch.float32) + 0.5) / self.n_fut,
                persistent=False,
            )
        self.raw_q = nn.Parameter(init_q.log())

        self.in_norm = RMSNorm(self.d_val)

        # Time-frequency grid encoder (anchor-recentered quadratures + local means + 6 invariants).
        self.cell = nn.Sequential(
            nn.Linear(3 * self.d_val + 6, self.d_grid),
            RMSNorm(self.d_grid),
            nn.GELU(),
        )
        self.time_emb = nn.Linear(2, self.d_grid)
        self.freq_emb = nn.Linear(1, self.d_grid)
        self.kv = nn.Linear(self.d_grid, 2 * self.d_grid, bias=False)
        self.q_time = nn.Parameter(torch.randn(self.n_hist, self.d_grid) * 0.1)
        self.q_freq = nn.Parameter(torch.randn(num_latents, self.d_grid) * 0.1)
        # Non-decaying uniform block statistics (mean + peak) for historical blocks (D2) and future bins (A1).
        self.box_proj = nn.Linear(2 * self.d_val, self.d_grid)
        if self.n_fut > 0:
            self.q_fut = nn.Parameter(torch.randn(self.n_fut, self.d_grid) * 0.1)
            self.fut_box_proj = nn.Linear(2 * self.d_val, self.d_grid)
        self.out_proj = nn.Linear(self.d_grid, d_model)

        # Cutoff harmonic projections lifted from compact d_val space to d_model.
        self.in_proj = nn.Linear(self.d_val, d_model, bias=False)
        self.pair_proj = nn.Linear(2 * self.d_val, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)

        # Fused gate + causal damping + bounded relative frequency detuning head.
        self.ctrl_head = nn.Linear(d_model, 3)
        nn.init.zeros_(self.ctrl_head.weight[1:])
        with torch.no_grad():
            self.ctrl_head.bias.copy_(torch.tensor([-2.5, -4.0, 0.0]))
        self.delta_pair = nn.Linear(d_model, 2 * self.d_val, bias=False)
        nn.init.normal_(self.delta_pair.weight, std=0.01)
        self.dec_scale = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _unique_time(t_step: torch.Tensor) -> torch.Tensor:
        """Collapse stride-0 uniform batches to a single shared time row."""
        if t_step.size(0) == 1 or t_step.stride(0) == 0:
            return t_step[:1]
        return t_step

    @staticmethod
    def _per_channel_quadrature_dt(
        t_step: torch.Tensor, seen: torch.Tensor
    ) -> torch.Tensor:
        """Trapezoidal quadrature over each channel's own valid observations.

        Matches uniform trapezoidal weights on complete grids while remaining strictly
        invariant to inserting unobserved (padding) timestamps into the shared grid.
        """
        obs = seen.bool()
        bk, length = obs.shape
        t_u = GatedCausalGaborBank._unique_time(t_step)[..., 0].float()
        if t_u.size(0) == 1:
            t = t_u.expand(bk, length)
        elif t_u.size(0) == bk:
            t = t_u
        else:
            t = t_u[:, None, :].expand(t_u.size(0), bk // t_u.size(0), length).reshape(bk, length)

        if length <= 1:
            return obs.float().unsqueeze(-1).to(t_step.dtype)

        prev_t = torch.cummax(torch.where(obs, t, -torch.inf), dim=1).values
        prev_t = F.pad(prev_t[:, :-1], (1, 0), value=-torch.inf)
        next_t = torch.cummin(torch.where(obs, t, torch.inf).flip(1), dim=1).values.flip(1)
        next_t = F.pad(next_t[:, 1:], (0, 1), value=torch.inf)
        has_prev = torch.isfinite(prev_t)
        has_next = torch.isfinite(next_t)
        left = (t - prev_t).abs().clamp(min=1e-4)
        right = (next_t - t).abs().clamp(min=1e-4)
        dt = torch.where(
            has_prev & has_next,
            0.5 * (left + right),
            torch.where(has_prev, left, torch.where(has_next, right, 1.0)),
        )
        return (dt.clamp(0.1, 10.0) * obs.float()).unsqueeze(-1).to(t_step.dtype)

    @staticmethod
    def _time_features(anchors: torch.Tensor) -> torch.Tensor:
        """Signed linear + log-compressed coordinates supporting both past (<= 0) and future (> 0)."""
        return signed_time_features(anchors)

    def _segment_blocks(
        self,
        h_seg: torch.Tensor,
        t_u: torch.Tensor,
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
        """Compute local exponential Gabor block sums, anchors, and uniform block mean/peak.

        Trigonometric and exponential kernels are evaluated once per unique time grid `t_u`
        `(bt, T, 1)` and applied to all `bk // bt` channels via a single reassociated GEMM.
        """
        bk, seg_total, d_val = h_seg.shape
        bt = t_u.size(0)
        group = bk // bt
        t_eff = t_u.clamp_max(0.0)

        if seg_total >= n_blk:
            q, r = divmod(seg_total, n_blk)
            if r == 0:
                seg = q
                t_blk = t_u.reshape(bt, n_blk, seg, 1)
                t_eff_blk = t_eff.reshape(bt, n_blk, seg, 1)
                dt_blk = dt_seg.reshape(bt, group, n_blk, seg, 1)
                h_blk = h_seg.reshape(bt, group, n_blk, seg, d_val)
            else:
                # Distribute at most 1 pad element per block so every block is non-empty for T >= n_blk.
                seg = q + 1
                n_short = n_blk - r
                cut = n_short * q
                t_lo = t_u[:, :cut].reshape(bt, n_short, q, 1)
                t_eff_lo = t_eff[:, :cut].reshape(bt, n_short, q, 1)
                t_blk = torch.cat(
                    (
                        torch.cat((t_lo[:, :, :1], t_lo), dim=2),
                        t_u[:, cut:].reshape(bt, r, seg, 1),
                    ),
                    dim=1,
                )
                t_eff_blk = torch.cat(
                    (
                        torch.cat((t_eff_lo[:, :, :1], t_eff_lo), dim=2),
                        t_eff[:, cut:].reshape(bt, r, seg, 1),
                    ),
                    dim=1,
                )
                dt_lo = F.pad(
                    dt_seg[:, :cut].reshape(bt, group, n_short, q, 1), (0, 0, 1, 0)
                )
                dt_blk = torch.cat(
                    (dt_lo, dt_seg[:, cut:].reshape(bt, group, r, seg, 1)), dim=2
                )
                h_lo = F.pad(
                    h_seg[:, :cut].reshape(bt, group, n_short, q, d_val), (0, 0, 1, 0)
                )
                h_blk = torch.cat(
                    (h_lo, h_seg[:, cut:].reshape(bt, group, r, seg, d_val)), dim=2
                )
        else:
            seg = 1
            pad = n_blk - seg_total
            t_u_p = torch.cat([t_u[:, :1].expand(bt, pad, 1), t_u], dim=1)
            t_eff_p = torch.cat([t_eff[:, :1].expand(bt, pad, 1), t_eff], dim=1)
            dt_p = F.pad(dt_seg, (0, 0, pad, 0))
            h_p = F.pad(h_seg, (0, 0, pad, 0))
            t_blk = t_u_p.reshape(bt, n_blk, seg, 1)
            t_eff_blk = t_eff_p.reshape(bt, n_blk, seg, 1)
            dt_blk = dt_p.reshape(bt, group, n_blk, seg, 1)
            h_blk = h_p.reshape(bt, group, n_blk, seg, d_val)

        # Non-decaying uniform block statistics (D2): every observation in the block gets weight 1.
        obs_blk = (dt_blk > 0).to(h_seg.dtype)
        obs_sum = obs_blk.sum(dim=3)
        masked_h = h_blk * obs_blk
        box_mean = (masked_h.sum(dim=3) / obs_sum.clamp(min=1.0)).float().flatten(0, 1)
        box_peak = masked_h.abs().amax(dim=3).float().flatten(0, 1)
        box_valid = (obs_sum.squeeze(-1) > 0).flatten(0, 1)

        # Local reference per block (<= 0); guarantees non-positive exponent inside each block.
        t_end = t_eff_blk.amax(dim=2, keepdim=True)  # (bt, n_blk, 1, 1)
        tau_b = tau.view(1, 1, 1, self.M)
        omega_b = omega.view(1, 1, 1, self.M)

        # Both decay factors must compose as exp(a) * exp(b) = exp(a + b).
        # A lower bound on each exponent adds spurious mass across large gaps.
        exp_loc = ((t_eff_blk - t_end) / tau_b).clamp_max(0.0).exp()
        angles = t_blk * omega_b
        c, s = angles.cos(), angles.sin()
        ce, se = c * exp_loc, s * exp_loc

        w_mat = torch.cat(
            (ce.transpose(2, 3), se.transpose(2, 3), exp_loc.transpose(2, 3)),
            dim=2,
        ).reshape(bt * n_blk, 3 * self.M, seg)
        # Reassociate dt_blk into h_blk so w_mat stays channel-independent.
        hw = (h_blk * dt_blk.to(h_seg.dtype)).permute(0, 2, 3, 1, 4).reshape(
            bt * n_blk, seg, group * d_val
        )
        proj_blk = (
            torch.bmm(w_mat.to(h_seg.dtype), hw)
            .float()
            .view(bt, n_blk, 3, self.M, group, d_val)
            .permute(0, 4, 3, 1, 2, 5)
            .reshape(bk, self.M, n_blk, 3 * d_val)
        )

        # Accumulate uncentered moments in FP32 via one GEMM. sin^2 follows from 1 - cos^2.
        g_mat = torch.cat(
            (
                exp_loc.transpose(2, 3),
                ce.transpose(2, 3),
                se.transpose(2, 3),
                (ce * c).transpose(2, 3),
                (ce * s).transpose(2, 3),
            ),
            dim=2,
        ).reshape(bt * n_blk, 5 * self.M, seg)
        dt_m = dt_blk.squeeze(-1).permute(0, 2, 3, 1).reshape(bt * n_blk, seg, group)
        with torch.amp.autocast(device_type=h_seg.device.type, enabled=False):
            stats_blk = (
                torch.bmm(g_mat, dt_m)
                .view(bt, n_blk, 5, self.M, group)
                .permute(0, 4, 3, 1, 2)
                .reshape(bk, self.M, n_blk, 5)
            )
        return proj_blk, stats_blk, t_end, box_mean, box_peak, box_valid

    def _causal_block_projections(
        self,
        h: torch.Tensor,
        t_u: torch.Tensor,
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
        torch.Tensor,
    ]:
        """Fused causal Gabor ridge projections, local-frame recentering, and cell invariants.

        Composes the 2x2 ridge inverse and per-anchor local-frame phase rotation into one 3x3
        scalar matrix applied via a single batched matmul, then computes invariants directly
        from local-frame quadratures using norm isometry and scalar phase-difference rotation.
        """
        bk, total_len, d_val = h.shape
        bt = t_u.size(0)
        group = bk // bt
        hist_len = total_len if history_length is None else min(history_length, total_len)

        h_hist = h[:, :hist_len]
        t_hist = t_u[:, :hist_len]
        dt_hist = dt_w[:, :hist_len]

        n_blk = self.n_hist
        use_multiscale = (
            self.n_global > 0
            and self.n_recent > 0
            and hist_len * self.n_recent > self.recent_window * n_blk
        )
        if use_multiscale:
            split = hist_len - self.recent_window
            g_proj, g_stats, g_tend, g_bm, g_bp, g_bv = self._segment_blocks(
                h_hist[:, :split], t_hist[:, :split], dt_hist[:, :split], omega, tau, self.n_global
            )
            r_proj, r_stats, r_tend, r_bm, r_bp, r_bv = self._segment_blocks(
                h_hist[:, split:], t_hist[:, split:], dt_hist[:, split:], omega, tau, self.n_recent
            )
            proj_blk = torch.cat((g_proj, r_proj), dim=2)
            stats_blk = torch.cat((g_stats, r_stats), dim=2)
            t_end = torch.cat((g_tend, r_tend), dim=1)
            box_mean = torch.cat((g_bm, r_bm), dim=1)
            box_peak = torch.cat((g_bp, r_bp), dim=1)
            box_valid = torch.cat((g_bv, r_bv), dim=1)
        else:
            proj_blk, stats_blk, t_end, box_mean, box_peak, box_valid = self._segment_blocks(
                h_hist, t_hist, dt_hist, omega, tau, n_blk
            )

        # Semigroup transition matrix A[k, b] = exp((t_end[b] - t_end[k]) / tau) for b <= k, else 0.
        t_anchors_u = t_end.squeeze(2)  # (bt, n_blk, 1)
        dt_anchors = t_anchors_u[:, None, :, :] - t_anchors_u[:, :, None, :]
        decay_m = (
            (dt_anchors.clamp_max(0.0) / tau.view(1, 1, 1, self.M)).exp()
            * self.causal_mask.view(1, n_blk, n_blk, 1)
        ).permute(0, 3, 1, 2).reshape(bt * self.M, n_blk, n_blk)

        # Compose projections and moments together in one FP32 batched matmul across all channels.
        col_dim = 3 * d_val + 5
        rhs = (
            torch.cat((proj_blk, stats_blk), dim=-1)
            .view(bt, group, self.M, n_blk, col_dim)
            .permute(0, 2, 3, 1, 4)
            .reshape(bt * self.M, n_blk, group * col_dim)
        )
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            comp = (
                torch.bmm(decay_m, rhs)
                .view(bt, self.M, n_blk, group, col_dim)
                .permute(0, 3, 1, 2, 4)
                .reshape(bk, self.M, n_blk, col_dim)
            )
            comp_proj = comp[..., : 3 * d_val].view(bk, self.M, n_blk, 3, d_val)
            cs = comp[..., 3 * d_val :]
            phase_u = t_anchors_u.transpose(1, 2) * omega.view(1, self.M, 1)  # (bt, M, n_blk)
            triples, c_last, s_last = self._fused_ridge_recenter(
                comp_proj, cs, phase_u, bt, group
            )
            valid_m = cs[..., 0] > 1e-6  # (bk, M, n_blk)
            invariants = self._local_invariants(
                triples, phase_u, cs[..., 0], self.period.float(), valid_m, bt, group
            )

        return (
            triples,
            c_last,
            s_last,
            t_anchors_u,
            valid_m.transpose(1, 2),
            invariants,
            box_mean,
            box_peak,
            box_valid,
        )

    @staticmethod
    def _fused_ridge_recenter(
        comp_proj: torch.Tensor,
        cs: torch.Tensor,
        phase_u: torch.Tensor,
        bt: int,
        group: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compose 2x2 ridge inverse with local-frame rotation into one 3x3 batched matmul."""
        bk, m, n_blk, _, d_val = comp_proj.shape
        denom = cs[..., 0].clamp(min=1e-6)
        inv_d = 1.0 / denom
        cos_mean = cs[..., 1] * inv_d
        sin_mean = cs[..., 2] * inv_d

        ridge = 0.05
        xx_sum = cs[..., 3]
        yy_sum = cs[..., 0] - xx_sum
        xy_sum = cs[..., 4]
        xx = (xx_sum * inv_d - cos_mean.square()).clamp_min(0.0) + ridge
        yy = (yy_sum * inv_d - sin_mean.square()).clamp_min(0.0) + ridge
        xy = xy_sum * inv_d - cos_mean * sin_mean
        inv_det_d = inv_d / (xx * yy - xy.square()).clamp_min(ridge**2)

        a11 = (yy * inv_det_d).view(bt, group, m, n_blk)
        a12 = (-xy * inv_det_d).view(bt, group, m, n_blk)
        a22 = (xx * inv_det_d).view(bt, group, m, n_blk)
        cm_g = cos_mean.view(bt, group, m, n_blk)
        sm_g = sin_mean.view(bt, group, m, n_blk)
        a13 = -(a11 * cm_g + a12 * sm_g)
        a23 = -(a12 * cm_g + a22 * sm_g)

        cos_u = phase_u.cos()
        sin_u = phase_u.sin()
        ca, sa = cos_u[:, None], sin_u[:, None]
        z0 = torch.zeros_like(inv_d)
        mat = torch.stack(
            (
                torch.stack((z0, z0, inv_d), dim=-1),
                torch.stack(
                    (
                        (ca * a11 + sa * a12).reshape(bk, m, n_blk),
                        (ca * a12 + sa * a22).reshape(bk, m, n_blk),
                        (ca * a13 + sa * a23).reshape(bk, m, n_blk),
                    ),
                    dim=-1,
                ),
                torch.stack(
                    (
                        (-sa * a11 + ca * a12).reshape(bk, m, n_blk),
                        (-sa * a12 + ca * a22).reshape(bk, m, n_blk),
                        (-sa * a13 + ca * a23).reshape(bk, m, n_blk),
                    ),
                    dim=-1,
                ),
            ),
            dim=-2,
        )  # (bk, M, n_blk, 3, 3)

        triples = torch.bmm(
            mat.reshape(-1, 3, 3), comp_proj.reshape(-1, 3, d_val)
        ).view(bk, m, n_blk, 3, d_val)

        # Recover global-frame cutoff quadratures only at the final anchor (1/n_blk cost).
        c_last_loc = triples[:, :, -1, 1].view(bt, group, m, d_val)
        s_last_loc = triples[:, :, -1, 2].view(bt, group, m, d_val)
        cl_cos, cl_sin = cos_u[:, None, :, -1:], sin_u[:, None, :, -1:]
        c_last = (c_last_loc * cl_cos - s_last_loc * cl_sin).reshape(bk, m, d_val)
        s_last = (s_last_loc * cl_cos + c_last_loc * cl_sin).reshape(bk, m, d_val)
        return triples, c_last, s_last

    @staticmethod
    def _local_invariants(
        triples: torch.Tensor,
        phase_u: torch.Tensor,
        mass: torch.Tensor,
        periods: torch.Tensor,
        valid_m: torch.Tensor,
        bt: int,
        group: int,
    ) -> torch.Tensor:
        """Compute amplitude, SNR, phase coherence, effective mass, and cycle coverage."""
        bk, m, n_blk, _, d_val = triples.shape
        cs_loc = triples[..., 1:, :]  # (bk, M, n_blk, 2, d_val)
        amp = (cs_loc.square().sum(dim=(-2, -1)) / d_val + 1e-8).sqrt().masked_fill(
            ~valid_m, 0.0
        )
        snr = (amp / amp.mean(dim=1, keepdim=True).clamp(min=1e-4)).masked_fill(
            ~valid_m, 0.0
        )

        if n_blk > 1:
            c_loc, s_loc = triples[..., 1, :], triples[..., 2, :]
            re_loc = (cs_loc[:, :, 1:] * cs_loc[:, :, :-1]).sum(dim=(-2, -1)) / d_val
            im_loc = (
                s_loc[:, :, 1:] * c_loc[:, :, :-1] - c_loc[:, :, 1:] * s_loc[:, :, :-1]
            ).sum(dim=-1) / d_val
            dphi_u = phase_u[:, :, 1:] - phase_u[:, :, :-1]
            cd, sd = dphi_u.cos()[:, None], dphi_u.sin()[:, None]
            re_g = re_loc.view(bt, group, m, n_blk - 1)
            im_g = im_loc.view(bt, group, m, n_blk - 1)
            re_dot = (re_g * cd - im_g * sd).reshape(bk, m, n_blk - 1)
            im_dot = (im_g * cd + re_g * sd).reshape(bk, m, n_blk - 1)
            coh_denom = (amp[:, :, 1:] * amp[:, :, :-1]).clamp(min=1e-6)
            pair_valid = valid_m[:, :, 1:] & valid_m[:, :, :-1]
            coh_cos = (re_dot / coh_denom).clamp(-1.0, 1.0).masked_fill(~pair_valid, 0.0)
            coh_sin = (im_dot / coh_denom).clamp(-1.0, 1.0).masked_fill(~pair_valid, 0.0)
            zeros = torch.zeros_like(amp[:, :, :1])
            coh_cos = torch.cat((zeros, coh_cos), dim=2)
            coh_sin = torch.cat((zeros, coh_sin), dim=2)
        else:
            coh_cos = torch.zeros_like(amp)
            coh_sin = torch.zeros_like(amp)

        pos_mass = mass.clamp_min(0.0)
        eff_mass = (torch.log1p(pos_mass) / 8.0).masked_fill(~valid_m, 0.0)
        cycle_cov = (
            torch.log1p(pos_mass / periods.view(1, m, 1)) / 4.0
        ).masked_fill(~valid_m, 0.0)

        return torch.stack(
            (torch.log1p(amp), torch.log1p(snr), coh_cos, coh_sin, eff_mass, cycle_cov),
            dim=-1,
        ).transpose(1, 2)

    def _encode_future_anchors(
        self,
        h_grid: torch.Tensor,
        t_u: torch.Tensor,
        w_f: torch.Tensor,
        hist_len: int,
        query_steps: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `n_fut` aligned future anchor tokens on `[q_min, q_max]` (A1).

        Bin coordinates and memberships depend solely on query timestamps, keeping future
        encoding invariant to query permutation and identical between past-only and NaN-padded
        future inputs.
        """
        bk, total_len, d_val = h_grid.shape
        dtype = h_grid.dtype
        device = h_grid.device
        has_future = total_len > hist_len

        if query_steps is not None:
            q_u = self._unique_time(query_steps).float()
        elif has_future:
            q_u = t_u[:, hist_len:]
        else:
            q_u = torch.arange(1, self.n_fut + 1, device=device, dtype=torch.float32).view(
                1, self.n_fut, 1
            )

        bt_q = q_u.size(0)
        q_min = q_u.amin(dim=1, keepdim=True)  # (bt_q, 1, 1)
        q_max = q_u.amax(dim=1, keepdim=True)  # (bt_q, 1, 1)
        fut_anchors_u = q_min + self.fut_centers.view(1, self.n_fut, 1) * (q_max - q_min)

        fut_time_u = self.time_emb(self._time_features(fut_anchors_u).to(dtype))
        fut_tokens_u = fut_time_u + self.q_fut.to(dtype)
        if bt_q == 1:
            fut_tokens = fut_tokens_u.expand(bk, -1, -1)
        else:
            fut_tokens = fut_tokens_u[:, None].expand(bt_q, bk // bt_q, -1, -1).reshape(
                bk, self.n_fut, self.d_grid
            )

        if has_future:
            h_fut = h_grid[:, hist_len:]
            t_fut_u = t_u[:, hist_len:]
            obs_fut = (w_f[:, hist_len:] > 0).to(dtype)  # (bk, H, 1)
            bt_f = max(t_fut_u.size(0), bt_q)
            group_f = bk // bt_f
            raw_span = q_max.expand(bt_f, -1, -1) - q_min.expand(bt_f, -1, -1)
            single_pt = raw_span < 1e-4  # (bt_f, 1, 1): degenerate H == 1 / identical query timestamps
            span = raw_span.clamp(min=1e-4)
            pos = (
                (t_fut_u.expand(bt_f, -1, -1) - q_min.expand(bt_f, -1, -1)) / span
            ).clamp(0.0, 1.0)
            bin_idx_u = (pos * self.n_fut).long().clamp(max=self.n_fut - 1)  # (bt_f, H, 1)

            one_hot_f = F.one_hot(bin_idx_u.squeeze(-1), self.n_fut).float()  # (bt_f, H, n_fut)
            # When all queries share one coordinate (e.g. H == 1), populate every future slot uniformly.
            one_hot_f = torch.where(single_pt, torch.ones_like(one_hot_f), one_hot_f)
            # Multiply obs_fut into h_fut once to reuse channel-independent one_hot.
            obs_g = obs_fut.view(bt_f, group_f, -1, 1)
            h_obs = (h_fut.view(bt_f, group_f, -1, d_val) * obs_g).permute(0, 2, 1, 3).reshape(
                bt_f, -1, group_f * d_val
            )
            with torch.amp.autocast(device_type=device.type, enabled=False):
                counts = (
                    torch.bmm(
                        one_hot_f.transpose(1, 2),
                        obs_g.float().squeeze(-1).transpose(1, 2),
                    )
                    .transpose(1, 2)
                    .reshape(bk, self.n_fut)
                )
            fut_valid = counts > 0
            fut_mean = (
                torch.bmm(one_hot_f.to(dtype).transpose(1, 2), h_obs)
                .float()
                .view(bt_f, self.n_fut, group_f, d_val)
                .transpose(1, 2)
                .reshape(bk, self.n_fut, d_val)
                / counts.clamp(min=1.0).unsqueeze(-1)
            )

            bin_idx_bk = (
                bin_idx_u.expand(bk, -1, d_val)
                if bt_f == 1
                else bin_idx_u[:, None].expand(bt_f, group_f, -1, d_val).reshape(bk, -1, d_val)
            )
            masked_abs = h_fut.abs() * obs_fut
            fut_peak = torch.zeros(bk, self.n_fut, d_val, device=device, dtype=dtype)
            fut_peak = fut_peak.scatter_reduce(1, bin_idx_bk, masked_abs, reduce="amax").float()
            single_bk = (
                single_pt.expand(bk, 1, 1)
                if bt_f == 1
                else single_pt[:, None].expand(bt_f, group_f, 1, 1).reshape(bk, 1, 1)
            )
            fut_peak = torch.where(
                single_bk,
                masked_abs.amax(dim=1, keepdim=True).expand(-1, self.n_fut, -1).float(),
                fut_peak,
            )

            fut_box = self.fut_box_proj(torch.cat((fut_mean, fut_peak), dim=-1).to(dtype))
            fut_tokens = fut_tokens + fut_box.masked_fill(~fut_valid.unsqueeze(-1), 0.0)

        return fut_tokens, fut_anchors_u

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
        qh = query.reshape(b * n, self.axial_heads, 1, head_dim)
        kh = k.reshape(b * n, m, self.axial_heads, head_dim).transpose(1, 2)
        vh = v.reshape(b * n, m, self.axial_heads, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            qh,
            kh,
            vh,
            attn_mask=safe.reshape(b * n, 1, 1, m),
        )
        return out.transpose(1, 2).reshape(b, n, d).masked_fill(~has_key, 0.0)

    def forward(
        self,
        val_tokens: torch.Tensor,
        t_step: torch.Tensor,
        dt_w: torch.Tensor,
        history_length: int | None = None,
        query_steps: torch.Tensor | None = None,
        *,
        return_mask: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, SpectralState]
        | tuple[torch.Tensor, torch.Tensor, SpectralState, torch.Tensor]
    ):
        """Encode multi-scale historical, future, and spectral latents from a unified Gabor grid."""
        bk = val_tokens.size(0)
        h_grid = self.in_norm(val_tokens)
        t_u = self._unique_time(t_step).float()
        w_f = dt_w.float()
        hist_len = (
            val_tokens.size(1)
            if history_length is None
            else min(history_length, val_tokens.size(1))
        )
        omega = self.omega.float().view(1, 1, self.M)
        tau = (
            self.raw_q.exp().clamp(2.0, 24.0).view(1, 1, self.M)
            * self.period.float().view(1, 1, self.M)
        ).clamp(min=1.0)

        (
            triples,
            c_last,
            s_last,
            hist_anchors_u,
            valid,
            invariants,
            box_mean,
            box_peak,
            box_valid,
        ) = self._causal_block_projections(h_grid, t_u, w_f, omega, tau, hist_len)

        dtype = val_tokens.dtype
        bt = hist_anchors_u.size(0)
        time_u = self.time_emb(self._time_features(hist_anchors_u).to(dtype))  # (bt, n_hist, d_grid)
        time = (
            time_u.expand(bk, -1, -1)
            if bt == 1
            else time_u[:, None].expand(bt, bk // bt, -1, -1).reshape(bk, self.n_hist, self.d_grid)
        )
        freq = self.freq_emb(self.freq_coords.to(dtype))  # (M, d_grid)

        # Split cell[0] weights to avoid materializing torch.cat((triples, invariants)).
        triples_flat = triples.transpose(1, 2).reshape(bk, self.n_hist, self.M, 3 * self.d_val).to(
            dtype
        )
        w_cell = self.cell[0].weight
        cell_lin = F.linear(triples_flat, w_cell[:, : 3 * self.d_val], self.cell[0].bias) + F.linear(
            invariants.to(dtype), w_cell[:, 3 * self.d_val :]
        )
        cells = self.cell[2](self.cell[1](cell_lin))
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
            (freq + self.q_freq.to(dtype)).expand(bk, -1, -1),
            keys.transpose(1, 2),
            values.transpose(1, 2),
            valid.transpose(1, 2),
        )

        if self.n_fut > 0:
            fut_tokens, fut_anchors_u = self._encode_future_anchors(
                h_grid, t_u, w_f, hist_len, query_steps
            )
            temporal_all = torch.cat((temporal, fut_tokens), dim=1)
            bt_a = max(hist_anchors_u.size(0), fut_anchors_u.size(0))
            anchors_u = torch.cat(
                (hist_anchors_u.expand(bt_a, -1, -1), fut_anchors_u.expand(bt_a, -1, -1)),
                dim=1,
            )
        else:
            temporal_all = temporal
            anchors_u = hist_anchors_u

        # Match caller's time batch dimension while preserving stride(0) == 0 on uniform grids.
        out_b = max(t_step.size(0), anchors_u.size(0))
        if anchors_u.size(0) == 1:
            anchors = anchors_u.expand(out_b, -1, -1)
        elif anchors_u.size(0) == out_b:
            anchors = anchors_u
        else:
            anchors = anchors_u[:, None].expand(
                anchors_u.size(0), out_b // anchors_u.size(0), -1, -1
            ).reshape(out_b, -1, 1)

        z = self.out_proj(torch.cat((temporal_all, spectral), dim=1))
        z_cutoff = self.pair_proj(torch.cat((c_last, s_last), dim=-1).to(dtype))
        z = torch.cat((z[:, : self.num_blocks], z[:, self.num_blocks :] + z_cutoff), dim=1)
        z = self.out_norm(z)
        if return_mask:
            hist_valid = valid.any(dim=-1) | box_valid  # (bk, n_hist)
            if self.n_fut > 0:
                fut_mask = torch.ones((bk, self.n_fut), device=z.device, dtype=torch.bool)
                anchor_valid = torch.cat((hist_valid, fut_mask), dim=1)
            else:
                anchor_valid = hist_valid
            return z, anchors, (c_last, s_last), anchor_valid
        return z, anchors, (c_last, s_last)

    def decode(
        self,
        z_spectral: torch.Tensor,
        raw_state: SpectralState,
        t_step_query: torch.Tensor,
    ) -> torch.Tensor:
        """Synthesize gated harmonic features with causal damping and bounded detuning."""
        bk, m, _ = z_spectral.shape
        c_raw, s_raw = raw_state

        ctrl = self.ctrl_head(z_spectral).float()
        gate = torch.sigmoid(ctrl[..., :1]) * (self.dec_scale.float() / math.sqrt(m))
        decay_rate = 2.0 * torch.sigmoid(ctrl[..., 1:2])
        freq_shift = 0.1 * torch.tanh(ctrl[..., 2:3])

        dc, ds = (0.5 * torch.tanh(self.delta_pair(z_spectral).float())).chunk(2, dim=-1)
        c_eff = c_raw + dc
        s_eff = s_raw + ds

        omega_base = self.omega.float().view(1, 1, m)
        omega_eff = omega_base * (1.0 + freq_shift.transpose(1, 2))  # (BK, 1, M)
        tau = (
            self.raw_q.exp().clamp(2.0, 24.0).view(1, 1, m)
            * self.period.float().view(1, 1, m)
        ).clamp(min=1.0)
        rate = -decay_rate.transpose(1, 2) / tau  # (BK, 1, M)

        t_u = self._unique_time(t_step_query).float()
        bt, h, _ = t_u.shape
        t_pos = t_u.clamp(min=0.0)

        if bt == 1 or bt == bk:
            angles = t_u * omega_eff
            env = (t_pos * rate).clamp(min=-30.0).exp() * gate.transpose(1, 2)
        else:
            group = bk // bt
            angles = (t_u[:, None] * omega_eff.view(bt, group, 1, m)).reshape(bk, h, m)
            env = (
                (t_pos[:, None] * rate.view(bt, group, 1, m)).clamp(min=-30.0).exp()
                * gate.view(bt, group, 1, m)
            ).reshape(bk, h, m)

        cos_q = angles.cos() * env
        sin_q = angles.sin() * env
        out_val = torch.baddbmm(torch.bmm(cos_q, c_eff), sin_q, s_eff)
        return self.in_proj(out_val.to(z_spectral.dtype))
