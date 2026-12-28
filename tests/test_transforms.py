import pytest
import torch

from tsicl.normalization import Standardizer
from tsicl.temporal import TimeGrid


@pytest.mark.parametrize("eps", [0.0, 1e-7])
def test_standardizer_handles_missing_and_flat_channels(eps):
    x = torch.tensor([[1.0, torch.nan, 3.0], [2.0, 2.0, 2.0], [torch.nan] * 3])
    scaler = Standardizer.fit(x, eps=eps)
    torch.testing.assert_close(scaler.std[:, 0], torch.tensor([1.0 + eps, 1.0, 1.0]))
    torch.testing.assert_close(scaler.mean[:, 0], torch.tensor([2.0, 2.0, 0.0]))
    torch.testing.assert_close(scaler.denormalize(scaler.normalize(x)), x, equal_nan=True)


def test_time_grid_uses_only_history_for_scale():
    ctx, query = TimeGrid.from_coords(
        torch.tensor([0.0, 2.0, 4.0, 10.0]).view(1, -1, 1),
        torch.tensor([12.0, 1.0, 100.0]).view(1, -1, 1),
    )
    torch.testing.assert_close(ctx.flatten(), torch.tensor([-5.0, -4.0, -3.0, 0.0]))
    torch.testing.assert_close(query.flatten(), torch.tensor([1.0, -4.5, 45.0]))


def test_pooled_gabor_projection_matches_per_timestamp_projection():
    """Compare coefficients and gradients against explicit per-timestamp linear projection."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(42)
    bank = GatedCausalGaborBank(16, 8, min_period=2, max_period=36)
    x = torch.randn(2, 57, 16, requires_grad=True)
    t = torch.arange(-40.0, 17.0).view(1, -1, 1).expand(2, -1, -1)
    w = (torch.rand_like(t) > 0.2).float()
    _, _, state = bank(x, t, w)
    lifted = (bank.in_proj(state[0]), bank.in_proj(state[1]))
    omega = bank.omega[None, None, :]
    tau = (2 * torch.pi / omega) * bank.raw_q.exp().clamp(2, 24)
    win = (t / tau).clamp_max(0).exp() * w
    wt = (win / win.sum(dim=1, keepdim=True)).transpose(1, 2)
    projected = bank.in_proj(bank.in_norm(x))
    cos_t = torch.cos(t * omega).transpose(1, 2)
    sin_t = torch.sin(t * omega).transpose(1, 2)
    c_mean = (wt * cos_t).sum(dim=-1, keepdim=True)
    s_mean = (wt * sin_t).sum(dim=-1, keepdim=True)
    xx = ((wt * cos_t * cos_t).sum(dim=-1, keepdim=True) - c_mean.square()).clamp_min(0) + 0.05
    yy = ((wt * sin_t * sin_t).sum(dim=-1, keepdim=True) - s_mean.square()).clamp_min(0) + 0.05
    xy = (wt * cos_t * sin_t).sum(dim=-1, keepdim=True) - c_mean * s_mean
    cx = (wt * cos_t) @ projected - c_mean * (wt @ projected)
    cy = (wt * sin_t) @ projected - s_mean * (wt @ projected)
    det = (xx * yy - xy.square()).clamp_min(0.05**2)
    reference = ((yy * cx - xy * cy) / det, (xx * cy - xy * cx) / det)
    torch.testing.assert_close(lifted, reference, atol=1e-5, rtol=1e-4)
    inputs = (x, bank.in_proj.weight, bank.raw_q)

    def grads(outputs):
        return torch.autograd.grad(sum(o.square().sum() for o in outputs), inputs)

    torch.testing.assert_close(grads(lifted), grads(reference), atol=1e-5, rtol=1e-4)


def _reference_ridge(h, phase, weights):
    """Fit the two centered harmonics directly over the given prefix in float64."""
    angles = phase.double().transpose(1, 2)
    basis = torch.stack((angles.cos(), angles.sin()), dim=-1)
    weights = weights.double().unsqueeze(-1)
    values = h.double()[:, None]
    centered = basis - (weights * basis).sum(dim=2, keepdim=True)
    weighted_t = (weights * centered).transpose(-1, -2)
    gram = weighted_t @ centered
    reg = 0.05 * torch.eye(2, dtype=gram.dtype, device=h.device)
    result = torch.linalg.solve(gram + reg, weighted_t @ values)
    return result.to(h.dtype).unbind(dim=-2)


def test_ridge_last_history_anchor_on_irregular_grid():
    """The state uses the entire prefix and excludes all future covariates."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(38)
    bank = GatedCausalGaborBank(64, 16, num_blocks=8, grid_dim=12, recent_window=24)
    length = 177
    x = torch.randn(3, length + 8, bank.d_val)
    t = (torch.rand(3, length + 8, 1) + 0.5).cumsum(1)
    t = t - t[:, length - 1:length]
    history = t[:, :length]
    obs = torch.rand(3, length) > 0.3
    obs[1, -8:] = False
    obs[2] = False
    wh = bank._per_channel_quadrature_dt(history, obs)
    w = torch.cat((wh, torch.ones_like(t[:, length:])), dim=1)
    _, anchors, state = bank(x, t, w, history_length=length, query_steps=t[:, length:])
    torch.testing.assert_close(anchors[:, bank.n_hist - 1], torch.zeros(3, 1))

    tau = (2 * torch.pi / bank.omega) * bank.raw_q.exp().clamp(2, 24)
    mass = wh * (history / tau).exp()
    weights = (mass / mass.sum(dim=1, keepdim=True).clamp_min(1e-6)).transpose(1, 2)
    h = bank.in_proj(bank.in_norm(x[:, :length]))
    ref = _reference_ridge(h, history * bank.omega, weights)
    torch.testing.assert_close((bank.in_proj(state[0]), bank.in_proj(state[1])), ref, atol=1e-5, rtol=1e-4)


def test_ridge_anchor_after_long_gap_has_no_artificial_weight_floor():
    """Very old observations should vanish even after multiple block reductions."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(236)
    bank = GatedCausalGaborBank(8, 8, max_period=24, num_blocks=8)
    t = torch.arange(-2047.0, 1.0).reshape(1, -1, 1)
    w = (t < -1500).float()
    x = torch.randn(1, t.size(1), 8)
    _, anchors, (c, s) = bank(x, t, w)
    assert anchors[0, bank.n_hist - 1, 0] == 0
    # The shortest period is two steps and its initial time constant is 16.
    # exp(-1500/16) is below 2e-41. All values in this band should be negligible.
    for state in (c, s):
        torch.testing.assert_close(state[:, 0], torch.zeros_like(state[:, 0]), atol=1e-20, rtol=0)


@pytest.mark.parametrize("hist_len, recent_window", [(37, 256), (96, 24)])
def test_semigroup_block_projections_match_naive_causal_anchors(hist_len, recent_window):
    """Verify all historical anchors (uniform and multi-scale D1) + D2 box stats match naive sums."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(7)
    bank = GatedCausalGaborBank(12, 6, min_period=2, max_period=36, num_blocks=8, recent_window=recent_window)
    fut_len = 9
    x = torch.randn(2, hist_len + fut_len, 12)
    t = torch.arange(-float(hist_len - 1), float(fut_len + 1)).view(1, -1, 1).expand(2, -1, -1)
    w = (torch.rand_like(t) > 0.15).float()

    h = bank.in_norm(x)
    omega = bank.omega.float().view(1, 1, bank.M)
    tau = ((2.0 * torch.pi / omega) * bank.raw_q.exp().clamp(2.0, 24.0).view(1, 1, bank.M)).clamp(min=1.0)
    triples, c_last, s_last, anchors_u, _, _, box_mean, box_peak, _ = bank._causal_block_projections(
        h, bank._unique_time(t).float(), w.float(), omega, tau, history_length=hist_len
    )
    anchors = anchors_u.expand(2, -1, -1)
    mu_all = triples[:, :, :, 0].transpose(1, 2)
    c_loc = triples[:, :, :, 1].transpose(1, 2)
    s_loc = triples[:, :, :, 2].transpose(1, 2)

    # Reconstruct exact balanced disjoint block slices used by uniform or multi-scale D1 partitioning.
    def balanced_spans(start: int, stop: int, count: int) -> list[tuple[int, int]]:
        length = stop - start
        if length >= count:
            q, r = divmod(length, count)
            n_short = count - r
            pos = start
            out = []
            for k in range(count):
                width = q if k < n_short else q + 1
                out.append((pos, pos + width))
                pos += width
            return out
        pad = count - length
        return [(start, start)] * pad + [(start + i, start + i + 1) for i in range(length)]

    n_blk = bank.n_hist
    use_ms = bank.n_global > 0 and bank.n_recent > 0 and hist_len * bank.n_recent > recent_window * n_blk
    if use_ms:
        split = hist_len - recent_window
        spans = balanced_spans(0, split, bank.n_global) + balanced_spans(split, hist_len, bank.n_recent)
    else:
        spans = balanced_spans(0, hist_len, n_blk)

    assert len(spans) == n_blk
    for k, (lo, hi) in enumerate(spans):
        tk = t[:, :hi]
        wk = w[:, :hi]
        hk = h[:, :hi]
        t_anc = anchors[:, k].view(2, 1, 1)
        win = ((tk.clamp_max(0.0) - t_anc) / tau).clamp_max(0.0).exp() * wk
        denom = win.sum(dim=1, keepdim=True).clamp(min=1e-6).transpose(1, 2)
        wt = win.transpose(1, 2) / denom
        torch.testing.assert_close(mu_all[:, k], wt @ hk, atol=1e-4, rtol=1e-4)
        ref = _reference_ridge(hk, (tk - t_anc) * omega, wt)
        torch.testing.assert_close((c_loc[:, k], s_loc[:, k]), ref, atol=1e-4, rtol=1e-4)
        if k == n_blk - 1:
            ref_global = _reference_ridge(hk, tk * omega, wt)
            torch.testing.assert_close((c_last, s_last), ref_global, atol=1e-4, rtol=1e-4)

        # Verify non-decaying block mean and absolute peak (D2) over [lo, hi).
        obs_b = (w[:, lo:hi] > 0).float()
        hb = h[:, lo:hi] * obs_b
        ref_mean = hb.sum(dim=1) / obs_b.sum(dim=1).clamp(min=1.0)
        ref_peak = hb.abs().amax(dim=1)
        torch.testing.assert_close(box_mean[:, k], ref_mean, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(box_peak[:, k], ref_peak, atol=1e-4, rtol=1e-4)


def test_gabor_decode_frequency_shift_and_damping_gradients():
    """Decode applies bounded frequency detuning and causal damping with clean gradients."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(11)
    bank = GatedCausalGaborBank(16, 8, min_period=2, max_period=36, num_blocks=8)
    x = torch.randn(2, 72, 16, requires_grad=True)
    t_all = torch.arange(-63.0, 9.0).view(1, -1, 1).expand(2, -1, -1)
    t_q = torch.arange(1.0, 9.0).view(1, -1, 1).expand(2, -1, -1)
    w = torch.ones_like(t_all)

    z_all, anchors, state = bank(x, t_all, w, history_length=64, query_steps=t_q)
    assert anchors.shape == (2, 8, 1)
    z_spec = z_all[:, bank.num_blocks :]
    out = bank.decode(z_spec, state, t_q)
    assert out.shape == (2, 8, 16)
    assert torch.isfinite(out).all()

    (out.square().mean() + z_all.square().mean()).backward()
    for name in (
        "ctrl_head",
        "delta_pair",
        "kv",
        "box_proj",
        "fut_box_proj",
        "out_proj",
        "pair_proj",
        "in_proj",
    ):
        mod = getattr(bank, name)
        assert mod.weight.grad is not None
        assert torch.isfinite(mod.weight.grad).all()
        assert mod.weight.grad.abs().max() > 0
    for param in (bank.q_time, bank.q_fut, bank.q_freq):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().max() > 0
    # Verify frequency-detuning row (row 2 of ctrl_head) gets active gradients.
    assert bank.ctrl_head.weight.grad[2].abs().max() > 0


def test_gabor_balanced_blocks_calendar_periods_and_h1_future_slots():
    """Verify balanced blocks leave 0 empty slots for T >= n_hist, calendar coverage, and H=1 future encoding."""
    from tsicl.temporal import GatedCausalGaborBank

    bank_full = GatedCausalGaborBank(512, num_latents=64, num_blocks=32)
    periods = bank_full.period
    for expected_p in (5.0, 60.0, 96.0, 144.0, 288.0, 672.0, 1440.0):
        assert torch.isclose(periods, torch.tensor(expected_p)).any(), f"missing period {expected_p}"

    bank = GatedCausalGaborBank(32, num_latents=16, num_blocks=32).eval()
    for t_len in (25, 49, 73):
        x = torch.randn(1, t_len, bank.d_val)
        t = torch.arange(-float(t_len - 1), 1.0).view(1, -1, 1)
        w = torch.ones_like(t)
        _, _, _, anchor_valid = bank(x, t, w, history_length=t_len, return_mask=True)
        assert anchor_valid[:, : bank.n_hist].all(), f"empty hist blocks at T={t_len}"

    # T < n_hist flags empty leading blocks while keeping observed tail and future slots valid.
    x_short = torch.randn(1, 8, bank.d_val)
    t_short = torch.arange(-7.0, 1.0).view(1, -1, 1)
    _, _, _, mask_short = bank(x_short, t_short, torch.ones_like(t_short), history_length=8, return_mask=True)
    assert not mask_short[0, : bank.n_hist - 8].any()
    assert mask_short[0, bank.n_hist - 8 :].all()

    # H == 1 populates all future anchor bins symmetrically and stays identical to past-only when NaN.
    x_h1 = torch.randn(1, 33, bank.d_val)
    t_h1 = torch.arange(-31.0, 2.0).view(1, -1, 1)
    q_h1 = t_h1[:, 32:]
    w_obs = torch.ones_like(t_h1)
    w_nan = w_obs.clone()
    w_nan[:, 32:] = 0.0
    z_obs, _, _ = bank(x_h1, t_h1, w_obs, history_length=32, query_steps=q_h1)
    z_nan, _, _ = bank(x_h1, t_h1, w_nan, history_length=32, query_steps=q_h1)
    z_past, _, _ = bank(x_h1[:, :32], t_h1[:, :32], w_obs[:, :32], history_length=32, query_steps=q_h1)
    torch.testing.assert_close(z_nan, z_past)
    # Every future anchor bin changes when the single H=1 future observation is present.
    fut_diff = (z_obs[0, bank.n_hist : bank.num_blocks] - z_nan[0, bank.n_hist : bank.num_blocks]).abs().max(dim=-1).values
    assert (fut_diff > 1e-4).all()


def test_gabor_anchor_phase_recentering_matches_local_frame():
    """Verify recentered (c_loc, s_loc) match direct projections in (t - t_anchor) and are shift-invariant."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(19)
    bank = GatedCausalGaborBank(16, 6, min_period=2, max_period=36, num_blocks=8)
    hist_len = 36
    x = torch.randn(2, hist_len, 16)
    t = torch.arange(-float(hist_len - 1), 1.0).view(1, -1, 1).expand(2, -1, -1)
    w = (torch.rand_like(t) > 0.1).float()
    omega = bank.omega.float().view(1, 1, bank.M)
    tau = ((2.0 * torch.pi / omega) * bank.raw_q.exp().clamp(2.0, 24.0).view(1, 1, bank.M)).clamp(min=1.0)

    triples, _, _, anchors_u, *_ = bank._causal_block_projections(
        x, bank._unique_time(t), w, omega, tau, history_length=hist_len
    )
    anchors = anchors_u.expand(2, -1, -1)
    c_loc = triples[:, :, :, 1].transpose(1, 2)
    s_loc = triples[:, :, :, 2].transpose(1, 2)

    # Compare against explicit local-frame projections at each historical anchor.
    seg = hist_len // bank.n_hist
    for k in range(bank.n_hist):
        end_idx = (k + 1) * seg
        tk = t[:, :end_idx]
        wk = w[:, :end_idx]
        xk = x[:, :end_idx]
        t_anc = anchors[:, k].view(2, 1, 1)
        rel = tk - t_anc
        win = (rel / tau).clamp_max(0.0).exp() * wk
        wt = win.transpose(1, 2) / win.sum(dim=1, keepdim=True).clamp(min=1e-6).transpose(1, 2)
        ref = _reference_ridge(xk, rel * omega, wt)
        torch.testing.assert_close((c_loc[:, k], s_loc[:, k]), ref, atol=1e-4, rtol=1e-4)

    # Shifting timestamps by an arbitrary constant offset leaves recentered quadratures unchanged.
    shift = -17.3
    triples_s, *_ = bank._causal_block_projections(
        x, bank._unique_time(t + shift), w, omega, tau, history_length=hist_len
    )
    torch.testing.assert_close(c_loc, triples_s[:, :, :, 1].transpose(1, 2), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_loc, triples_s[:, :, :, 2].transpose(1, 2), atol=1e-4, rtol=1e-4)


def test_axial_gabor_causality_future_isolation_and_empty_channel_safety():
    """History latents and cutoff state are strictly causal, future anchors are permutation-invariant."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(23)
    bank = GatedCausalGaborBank(32, 16, num_blocks=8, recent_window=16).eval()
    hist_len, fut_len = 64, 12
    x = torch.randn(3, hist_len + fut_len, 32, requires_grad=True)
    t = torch.arange(-float(hist_len - 1), float(fut_len + 1)).view(1, -1, 1).expand(3, -1, -1)
    q = t[:, hist_len:]
    w = torch.ones_like(t)
    w[1] = 0.0  # Completely empty channel.
    w[2, :48] = 0.0  # Channel observed only in the last quarter of history + future.

    z, anchors, state = bank(x, t, w, history_length=hist_len, query_steps=q)
    assert z.shape == (3, 24, 32)
    assert anchors.shape == (3, 8, 1)
    assert (anchors[0, : bank.n_hist, 0] <= 0.0).all()
    assert (anchors[0, bank.n_hist :, 0] > 0.0).all()
    assert torch.isfinite(z).all() and all(torch.isfinite(s).all() for s in state)
    (z.square().mean() + sum(s.square().mean() for s in state)).backward()
    assert torch.isfinite(x.grad).all()

    with torch.no_grad():
        # Changing future observations leaves historical latents, spectral latents and cutoff state untouched.
        x_fut_changed = x.detach().clone()
        x_fut_changed[:, hist_len:] += 10.0
        z_fc, anc_fc, state_fc = bank(x_fut_changed, t, w, history_length=hist_len, query_steps=q)
        torch.testing.assert_close(anc_fc, anchors)
        torch.testing.assert_close(z_fc[:, : bank.n_hist], z[:, : bank.n_hist])
        torch.testing.assert_close(z_fc[:, bank.num_blocks :], z[:, bank.num_blocks :])
        torch.testing.assert_close(state_fc, state)
        assert not torch.allclose(z_fc[0, bank.n_hist : bank.num_blocks], z[0, bank.n_hist : bank.num_blocks])

        # Permuting future observations and queries leaves future latents and anchors identical.
        perm = torch.tensor([5, 0, 11, 3, 8, 1, 9, 4, 10, 2, 7, 6])
        x_perm = torch.cat((x.detach()[:, :hist_len], x.detach()[:, hist_len:][:, perm]), dim=1)
        t_perm = torch.cat((t[:, :hist_len], q[:, perm]), dim=1)
        w_perm = torch.cat((w[:, :hist_len], w[:, hist_len:][:, perm]), dim=1)
        z_p, anc_p, _ = bank(x_perm, t_perm, w_perm, history_length=hist_len, query_steps=q[:, perm])
        torch.testing.assert_close(anc_p, anchors)
        torch.testing.assert_close(z_p, z, atol=1e-5, rtol=1e-5)

        # Perturbing the recent tail of history leaves early historical latents strictly unchanged.
        x_pert = x.detach().clone()
        x_pert[:, 48:hist_len] += 5.0
        z_pert, _, _ = bank(x_pert, t, w, history_length=hist_len, query_steps=q)
        early = anchors[0, : bank.n_hist, 0] < -15.5
        assert early.any()
        torch.testing.assert_close(z[:, : bank.n_hist][:, early], z_pert[:, : bank.n_hist][:, early])


def test_linear_detrender_fused_standardize_and_timegrid_stride():
    """Verify algebraic R^2 detrender + fused Standardizer and stride-0 TimeGrid preservation."""
    from tsicl.normalization import LinearDetrender

    torch.manual_seed(3)
    t = torch.arange(64.0).view(1, 64, 1).expand(4, -1, -1)
    q = torch.arange(64.0, 72.0).view(1, 8, 1).expand(4, -1, -1)
    ctx_g, q_g = TimeGrid.from_coords(t, q)
    assert ctx_g.stride(0) == 0 and q_g.stride(0) == 0
    torch.testing.assert_close(ctx_g[0], torch.arange(-63.0, 1.0).unsqueeze(-1))
    torch.testing.assert_close(q_g[0], torch.arange(1.0, 9.0).unsqueeze(-1))

    # Row 0: strong linear trend; Row 1: pure noise; Row 2: constant; Row 3: sparse NaNs + trend.
    x = torch.stack(
        (
            2.0 * ctx_g[0] + 5.0 + 0.1 * torch.randn(64, 1),
            torch.randn(64, 1),
            torch.full((64, 1), 7.0),
            -3.0 * ctx_g[0] + 10.0,
        )
    )
    x[3, ::3] = torch.nan

    d1 = LinearDetrender()
    d1.fit(x, ctx_g)
    det = d1.transform(x, ctx_g)
    s1 = Standardizer.fit(det)
    ref = s1.normalize(det)

    d2 = LinearDetrender()
    got, s2 = d2.fit_and_standardize(x, ctx_g)
    torch.testing.assert_close(d2.slope, d1.slope)
    torch.testing.assert_close(s2.mean, s1.mean)
    torch.testing.assert_close(s2.std, s1.std, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got, ref, equal_nan=True, atol=1e-4, rtol=1e-4)
    assert d2.applied.squeeze().tolist() == [True, False, False, True]
    assert d2.r2[0].item() > 0.99 and d2.norm_slope[0].item() > 0.9


def test_detrender_min_points_and_near_constant_standardizer_and_covar_trend_alignment():
    """Guard small-n OLS fits, preserve near-constant future levels, and align trended covariates."""
    from tsicl.normalization import LinearDetrender
    from tsicl.perceiver import Perceiver

    # n == 2 or n == 11 must never trigger linear detrending, even on an exact line.
    for n in (2, 3, 11):
        t = torch.arange(float(n)).view(1, n, 1)
        y = 3.0 * t + 5.0
        ld = LinearDetrender()
        ld.fit(y, t)
        assert not ld.applied.any()
        assert ld.slope.item() == 0.0
    t12 = torch.arange(12.0).view(1, 12, 1)
    ld12 = LinearDetrender()
    ld12.fit(3.0 * t12 + 5.0, t12)
    assert ld12.applied.item() is True
    torch.testing.assert_close(ld12.slope.view(()), torch.tensor(3.0))

    # Near-constant future-only covariate (std < CONSTANT_STD_TOL) keeps its level.
    near_const = torch.tensor([[1.0, 1.0 + 1e-6]])
    _, has_obs, varies = Standardizer.fit_with_stats(near_const, dim=1, eps=1e-7)
    assert has_obs.item() is True and varies.item() is False

    # When target is detrended, a trended covariate is also detrended on history only.
    ctx = torch.arange(-31.0, 1.0).view(1, 32, 1)
    qry = torch.arange(1.0, 9.0).view(1, 8, 1)
    t_all = torch.cat((ctx, qry), dim=1)
    y_trend = 2.0 * ctx + 0.1 * torch.sin(ctx)
    c_trend = 5.0 * t_all + 0.2 * torch.cos(t_all)
    c_flat = torch.sin(t_all)
    cov = torch.stack((c_trend, c_flat), dim=1)
    _, norm_cov, det, _, _ = Perceiver._normalize(y_trend, ctx, cov, qry)
    assert det.applied.item() is True
    # Continuation of the linear trend stays centered near 0 in the future (no runaway ramp).
    assert norm_cov[0, 0, 32:].abs().max().item() < 3.0
    # Changing the future scenario never changes historical normalized covariates.
    cov_alt = cov.clone()
    cov_alt[0, 0, 32:] += 100.0
    _, norm_cov_alt, _, _, _ = Perceiver._normalize(y_trend, ctx, cov_alt, qry)
    torch.testing.assert_close(norm_cov[:, :, :32], norm_cov_alt[:, :, :32])


@pytest.mark.parametrize("c_cov,t_len", [(1, 128), (2, 128), (4, 300)])
def test_innovation_ridge_slice_stats_match_per_window_summary(c_cov, t_len):
    """Verify disjoint-slice sufficient stats, expanded features, leverage, and window dedup match per-window solves."""
    from tsicl.retrieval import FourierInnovationRidge, _solve_spd

    torch.manual_seed(17 + c_cov)
    ridge = FourierInnovationRidge(32, windows=(32, 256, 2048)).eval()
    b, h = 3, 16
    x = torch.randn(b, 1 + c_cov, t_len + h, 1)
    obs = torch.rand(b, 1 + c_cov, t_len + h) > 0.15
    obs[:, 0, t_len:] = False
    obs[:, :, -1] = True
    if c_cov >= 2:
        obs[1, 2, t_len:] = False  # Past-only covariate in sample 1.
    ctx = torch.arange(-float(t_len - 1), 1.0).view(1, t_len, 1).expand(b, -1, -1)
    qry = torch.arange(1.0, float(h + 1)).view(1, h, 1).expand(b, -1, -1)

    actual = ridge(x.masked_fill(~obs.unsqueeze(-1), 0.0), obs, ctx, qry)

    # Rebuild reference by solving each window independently with the same expanded features & leak-free OOS.
    w_max = min(t_len, 2048)
    th = ctx[:, -w_max:, 0]
    tf = qry[..., 0]
    xh = x[:, :, t_len - w_max : t_len, 0]
    oh = obs[:, :, t_len - w_max : t_len]
    xf = x[:, 1:, t_len:, 0]
    of = obs[:, 1:, t_len:]
    bh, bf = ridge._harmonic_baselines(xh, oh, th, tf, need_fut_target=False)
    dh = xh - bh
    df = (xf - bf).transpose(1, 2)
    of_t = of.transpose(1, 2)
    has_fut_any = of.any(dim=-1)
    dh_x_exp, oh_x_exp, df_x_exp, of_x_exp = ridge._expand_features(
        dh[:, 1:].transpose(1, 2), oh[:, 1:].transpose(1, 2), df, of_t, th, tf, has_fut_any
    )
    p_dim = 4 * c_cov
    has_fut_p = of_x_exp.any(dim=1)
    global_usable = oh_x_exp.any(dim=1) & has_fut_p
    has_fut = (of_x_exp & global_usable[:, None, :]).any(dim=-1, keepdim=True)

    deltas, betas, parts = [], [], []
    for win in ridge.windows:
        w = min(w_max, win)
        wy = oh[:, 0, -w:].float()
        wx = (oh[:, 0, -w:, None] & oh_x_exp[:, -w:]).float()
        dy = dh[:, 0, -w:] * wy
        dx = dh_x_exp[:, -w:] * wx
        flat = ridge._slice_stats_flat(dy, wy, dx, wx)
        gram, rhs, dy_m, dx_m, vy, has_h, ny, reg_d = ridge._unpack_systems(flat, p_dim)
        usable = has_h & has_fut_p
        beta = _solve_spd(gram, rhs).squeeze(-1) * usable.float()
        var_res = (
            vy - (beta * rhs.squeeze(-1)).sum(-1, keepdim=True) - (reg_d * beta.square()).sum(-1, keepdim=True)
        ).clamp_min(0.0)
        valid_r2 = (ny >= 2.0) & (vy > 1e-6)
        r2_w = torch.where(valid_r2, (1.0 - var_res / vy.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(vy))
        rs_w = torch.where(valid_r2, var_res.sqrt().clamp_max(5.0), torch.zeros_like(vy))
        log_ny = torch.log1p(ny) / 8.0
        fut_mask = (of_x_exp & usable[:, None, :]).float()
        dxf_c = (df_x_exp - dx_m.unsqueeze(1)) * fut_mask
        d_w = torch.bmm(dxf_c, beta.unsqueeze(-1)).clamp(-10.0, 10.0)
        u_lev = _solve_spd(gram, dxf_c.transpose(1, 2)).transpose(1, 2)
        lev = ((dxf_c * u_lev).sum(-1, keepdim=True).clamp_min(0.0) / ny[:, :, None].clamp_min(1.0))
        log_lev = torch.log1p(lev).clamp_max(5.0)
        if w >= 8:
            vl = max(2, min(w // 4, 64))
            tr_len = w - vl
            tr_flat = ridge._slice_stats_flat(dy[:, :tr_len], wy[:, :tr_len], dx[:, :tr_len], wx[:, :tr_len])
            g_tr, r_tr, dym_tr, dxm_tr, _, hh_tr, ny_tr, _ = ridge._unpack_systems(tr_flat, p_dim)
            u_tr = hh_tr & has_fut_p
            b_tr = _solve_spd(g_tr, r_tr).squeeze(-1) * u_tr.float()
            # Leak-free harmonic baseline fitted strictly on [-w_max, -vl) using the window's basis phi_h.
            phi_h, _, _ = ridge._build_harmonic_basis(th, tf)
            phi_tr, phi_v = phi_h[:, : w_max - vl], phi_h[:, -vl:]
            oh_tr = oh[:, :, : w_max - vl].float()
            d_b = phi_h.size(-1)
            ph_k = phi_tr.expand(b, w_max - vl, d_b)[:, None].expand(b, 1 + c_cov, w_max - vl, d_b).reshape(b * (1 + c_cov), w_max - vl, d_b)
            g_h = torch.bmm((ph_k * oh_tr.reshape(b * (1 + c_cov), w_max - vl, 1)).transpose(1, 2), ph_k).view(b, 1 + c_cov, d_b, d_b)
            r_h = torch.bmm(xh[:, :, : w_max - vl] * oh_tr, phi_tr.expand(b, w_max - vl, d_b))
            th_tr = ridge._solve_harmonic_theta(g_h, r_h, oh_tr.sum(dim=2, keepdim=True))
            base_val_clean = torch.bmm(th_tr, phi_v.expand(b, vl, d_b).transpose(1, 2))
            dh_v_clean = xh[:, :, -vl:] - base_val_clean
            ctx_lag = min(2, w_max - vl)
            _, _, dh_xv_exp, _ = ridge._expand_features(
                dh[:, 1:, w_max - vl - ctx_lag : w_max - vl].transpose(1, 2),
                oh[:, 1:, w_max - vl - ctx_lag : w_max - vl].transpose(1, 2),
                dh_v_clean[:, 1:].transpose(1, 2),
                oh[:, 1:, -vl:].transpose(1, 2),
                th[:, w_max - vl - ctx_lag : w_max - vl],
                th[:, -vl:],
                has_fut_any,
            )
            oos_w = ridge._eval_oos(
                dh_v_clean[:, 0], dh_xv_exp, wy[:, -vl:], wx[:, -vl:], ny_tr, dym_tr, dxm_tr, usable & u_tr, b_tr
            )
        else:
            oos_w = torch.zeros_like(r2_w)
        deltas.append(d_w)
        betas.append(beta)
        parts.extend(
            (
                d_w,
                r2_w[:, None].expand_as(d_w),
                rs_w[:, None].expand_as(d_w),
                oos_w[:, None].expand_as(d_w),
                log_ny[:, None].expand_as(d_w),
                log_lev,
            )
        )
    for i in range(3):
        for j in range(i + 1, 3):
            ad = (deltas[i] - deltas[j]).abs().clamp_max(10.0)
            ni, nj = betas[i].norm(dim=-1, keepdim=True), betas[j].norm(dim=-1, keepdim=True)
            both = (ni > 1e-6) & (nj > 1e-6)
            cos_ij = ((betas[i] * betas[j]).sum(dim=-1, keepdim=True) / (ni * nj).clamp_min(1e-8)).clamp(-1.0, 1.0)
            distinct = min(w_max, ridge.windows[i]) != min(w_max, ridge.windows[j])
            bd = torch.where(both & distinct, 1.0 - cos_ij, torch.zeros_like(cos_ij))
            parts.extend((ad, bd[:, None].expand_as(ad)))
    parts.append(has_fut.float())
    feats = torch.cat(parts, dim=-1).masked_fill(~has_fut, 0.0)
    expected = ridge.proj(feats)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_innovation_ridge_r2_guard_trend_baseline_nonlinear_and_lag2():
    """Verify r2=0 on empty/single-obs windows, trended harmonic baseline, U-shape & lag-2 recovery, and leverage."""
    from tsicl.retrieval import FourierInnovationRidge, _solve_spd

    torch.manual_seed(0)
    ridge = FourierInnovationRidge(32, windows=(32, 128)).eval()

    # 1. r2 == 0 and resid_std == 0 when a window has 0 or 1 target observation (no spurious r2=1.0).
    t_len, h = 64, 8
    x = torch.randn(1, 2, t_len + h, 1)
    obs = torch.ones(1, 2, t_len + h, dtype=torch.bool)
    obs[:, 0, t_len:] = False
    obs[:, 0, t_len - 32 : t_len] = False
    ctx = torch.arange(-float(t_len - 1), 1.0).view(1, -1)
    qry = torch.arange(1.0, float(h + 1)).view(1, -1)
    bh, bf = ridge._harmonic_baselines(x[:, :, :t_len, 0], obs[:, :, :t_len], ctx, qry)
    dh, df = x[:, :, :t_len, 0] - bh, x[:, 1:, t_len:, 0] - bf[:, 1:]
    _, r2_0, rs_0, _, _ = ridge._scale_summary(dh[:, :, -32:], obs[:, :, t_len - 32 : t_len], df, obs[:, 1:, t_len:], obs[:, 1:, t_len:].any(-1))
    assert r2_0.item() == 0.0 and rs_0.item() == 0.0

    # 2. Adaptive period masking + linear trend in _harmonic_baselines avoids future fold-back on T=48 linear ramp.
    ctx48 = torch.arange(-47.0, 1.0).view(1, -1)
    qry24 = torch.arange(1.0, 25.0).view(1, -1)
    t_all = torch.cat((ctx48, qry24), dim=1)
    ramp = (t_all / 24.0 + 0.02 * torch.randn_like(t_all)).unsqueeze(1)
    _, bf_ramp = ridge._harmonic_baselines(ramp[:, :, :48], torch.ones(1, 1, 48, dtype=torch.bool), ctx48, qry24)
    assert (ramp[:, :, 48:] - bf_ramp).abs().max().item() < 0.2

    # 3. U-shape (y = |x|) and lag-2 (y[t] = x[t-2]) both recover high R^2 (linear-only gets ~0).
    t_long = torch.arange(-511.0, 17.0).view(1, -1, 1)
    x_drv = torch.randn(1, 528, 1)
    y_u = x_drv.abs()
    y_l2 = torch.cat((torch.zeros(1, 2, 1), x_drv[:, :-2]), dim=1)
    for y_sig in (y_u, y_l2):
        arr = torch.stack((torch.cat((y_sig[:, :512], torch.zeros(1, 16, 1)), dim=1), x_drv), dim=1)
        m = torch.ones(1, 2, 528, dtype=torch.bool)
        m[:, 0, 512:] = False
        bh_s, bf_s = ridge._harmonic_baselines(arr[:, :, :512, 0], m[:, :, :512], t_long[:, :512, 0], t_long[:, 512:, 0], need_fut_target=False)
        dh_s = arr[:, :, :512, 0] - bh_s
        df_s = (arr[:, 1:, 512:, 0] - bf_s).transpose(1, 2)
        xh_e, oh_e, xf_e, of_e = ridge._expand_features(
            dh_s[:, 1:].transpose(1, 2), m[:, 1:, :512].transpose(1, 2), df_s, m[:, 1:, 512:].transpose(1, 2),
            t_long[:, :512, 0], t_long[:, 512:, 0], m[:, 1:, 512:].any(-1),
        )
        wy = m[:, 0, :512].float()
        wx = (m[:, 0, :512, None] & oh_e).float()
        flat = ridge._slice_stats_flat(dh_s[:, 0] * wy, wy, xh_e * wx, wx)
        gram, rhs, _, _, vy, _, _, reg_d = ridge._unpack_systems(flat, 4)
        beta = _solve_spd(gram, rhs).squeeze(-1)
        var_res = (vy - (beta * rhs.squeeze(-1)).sum(-1, keepdim=True) - (reg_d * beta.square()).sum(-1, keepdim=True)).clamp_min(0.0)
        r2 = (1.0 - var_res / vy).item()
        assert r2 > 0.80, f"expected high R^2 (>0.80), got {r2}"

    # 4. Query permutation invariance of lag-expanded FourierInnovationRidge.
    perm = torch.tensor([5, 0, 15, 3, 12, 1, 9, 4, 14, 2, 11, 6, 8, 13, 7, 10])
    arr_p = torch.stack((torch.cat((y_l2[:, :512], torch.zeros(1, 16, 1)), dim=1), x_drv), dim=1)
    m_p = torch.ones(1, 2, 528, dtype=torch.bool)
    m_p[:, 0, 512:] = False
    out_base = ridge(arr_p, m_p, t_long[:, :512], t_long[:, 512:])
    arr_perm = torch.cat((arr_p[:, :, :512], arr_p[:, :, 512:][:, :, perm]), dim=2)
    m_perm = torch.cat((m_p[:, :, :512], m_p[:, :, 512:][:, :, perm]), dim=2)
    out_perm = ridge(arr_perm, m_perm, t_long[:, :512], t_long[:, 512:][:, perm])
    torch.testing.assert_close(out_perm, out_base[:, perm], atol=1e-5, rtol=1e-5)



def test_flat_history_stays_flat_across_batch_sizes():
    from tsicl.normalization import LinearDetrender

    # Regression from DAG 1.7, step index 2. A rounded FP32 sum used to
    # create a spurious standard deviation of 1.53e-5 for this flat series.
    t = torch.arange(4353.0).view(1, -1, 1)
    for batch in (1, 3, 10):
        x = torch.full((batch, t.size(1), 1), -147.18191528320312)
        x[:, ::11] = torch.nan
        det = LinearDetrender()
        history, stats = det.fit_and_standardize(x, t.expand_as(x))
        assert torch.all(history[torch.isfinite(x)] == 0)
        assert torch.all(stats.std == 1)
        assert torch.all(stats.normalize(x[:, -1:]) == 0)
        assert not det.applied.any()
        cov, _, varies = Standardizer.fit_with_stats(x, eps=1e-7)
        assert not varies.any()
        assert torch.all(cov.std == 1)
        assert torch.equal(cov.mean, stats.mean)
