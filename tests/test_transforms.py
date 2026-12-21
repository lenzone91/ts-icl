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
    torch.testing.assert_close(state, reference, atol=1e-5, rtol=1e-4)
    inputs = (x, bank.in_proj.weight, bank.raw_q)

    def grads(outputs):
        return torch.autograd.grad(sum(o.square().sum() for o in outputs), inputs)

    torch.testing.assert_close(grads(state), grads(reference), atol=1e-5, rtol=1e-4)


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
    x = torch.randn(3, length + 8, bank.d_grid)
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
    torch.testing.assert_close(state, ref, atol=1e-5, rtol=1e-4)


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
    c_all, s_all, mu_all, anchors, _, box_mean, box_peak, _ = bank._causal_block_projections(
        h, t.float(), w.float(), omega, tau, history_length=hist_len
    )

    # Reconstruct exact disjoint block slices used by uniform or multi-scale D1 partitioning.
    n_blk = bank.n_hist
    use_ms = bank.n_global > 0 and bank.n_recent > 0 and hist_len * bank.n_recent > recent_window * n_blk
    spans = []
    if use_ms:
        split = hist_len - recent_window
        for start, stop, count in ((0, split, bank.n_global), (split, hist_len, bank.n_recent)):
            seg = (stop - start + count - 1) // count
            pad = count * seg - (stop - start)
            for k in range(count):
                lo = max(start, start + k * seg - pad)
                hi = start + (k + 1) * seg - pad
                spans.append((lo, hi))
    else:
        seg = (hist_len + n_blk - 1) // n_blk
        pad = n_blk * seg - hist_len
        for k in range(n_blk):
            lo = max(0, k * seg - pad)
            hi = (k + 1) * seg - pad
            spans.append((lo, hi))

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
        ref = _reference_ridge(hk, tk * omega, wt)
        torch.testing.assert_close((c_all[:, k], s_all[:, k]), ref, atol=1e-4, rtol=1e-4)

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
        "freq_shift_head",
        "decay_head",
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

    c_all, s_all, _, anchors, *_ = bank._causal_block_projections(x, t, w, omega, tau, history_length=hist_len)
    c_loc, s_loc = bank._recenter_phase(c_all, s_all, anchors, omega)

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
    c_s, s_s, _, anc_s, *_ = bank._causal_block_projections(x, t + shift, w, omega, tau, history_length=hist_len)
    c_loc_s, s_loc_s = bank._recenter_phase(c_s, s_s, anc_s, omega)
    torch.testing.assert_close(c_loc, c_loc_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_loc, s_loc_s, atol=1e-4, rtol=1e-4)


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
