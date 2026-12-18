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


@pytest.mark.parametrize("irregular", [False, True])
def test_pooled_gabor_projection_matches_per_timestamp_projection(irregular):
    """Compare coefficients and gradients against explicit per-timestamp linear projection."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(42)
    bank = GatedCausalGaborBank(16, 8, min_period=2, max_period=36)
    x = torch.randn(2, 57, 16, requires_grad=True)
    t = torch.arange(-40.0, 17.0).view(1, -1, 1).expand(2, -1, -1)
    w = (torch.rand_like(t) > 0.2).float()
    if irregular:
        t = torch.linspace(-1, 0, 57).pow(3).mul(50).view(1, -1, 1).expand_as(t)
        w = w * bank._quadrature_dt(t)
    _, _, state = bank.encode(x, t, w)
    omega = bank.omega[None, None, :]
    tau = (2 * torch.pi / omega) * bank.raw_q.exp().clamp(2, 24)
    win = (t / tau).clamp(-30, 0).exp() * w
    if irregular:
        win = (tau.double() * ((t.double() / tau).exp() - ((t.double() - w) / tau).exp())).float()
    wt = (win / win.sum(dim=1, keepdim=True)).transpose(1, 2)
    projected = bank.in_proj(bank.in_norm(x))
    expected = []
    for fn in (torch.cos, torch.sin):
        weighted = wt * fn(t * omega).transpose(1, 2)
        mass = weighted.sum(dim=-1, keepdim=True)
        expected.append(2 * (weighted @ projected - mass * (wt @ projected)))
    reference = tuple(expected)
    torch.testing.assert_close(state, reference, atol=1e-5, rtol=1e-4)
    inputs = (x, bank.in_proj.weight, bank.raw_q)

    def grads(outputs):
        return torch.autograd.grad(sum(o.square().sum() for o in outputs), inputs)

    torch.testing.assert_close(grads(state), grads(reference), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("hist_len, recent_window", [(37, 256), (96, 24)])
def test_semigroup_block_projections_match_naive_causal_anchors(hist_len, recent_window):
    """Verify normalized regular-grid projections still match the original discrete sums."""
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
    c_all, s_all, mu_all, anchors, _ = bank._causal_block_projections(
        h, t.float(), w.float(), omega, tau, history_length=hist_len
    )

    for k in range(bank.n_hist):
        hi = hist_len + int(anchors[0, k, 0])
        tk = t[:, :hi]
        wk = w[:, :hi]
        hk = h[:, :hi]
        t_anc = anchors[:, k].view(2, 1, 1)
        win = ((tk.clamp_max(0.0) - t_anc) / tau).clamp(min=-30.0, max=0.0).exp() * wk
        denom = win.sum(dim=1, keepdim=True).clamp(min=1e-6).transpose(1, 2)
        wt = win.transpose(1, 2) / denom
        torch.testing.assert_close(mu_all[:, k], wt @ hk, atol=1e-4, rtol=1e-4)
        for fn, got in ((torch.cos, c_all[:, k]), (torch.sin, s_all[:, k])):
            weighted = wt * fn(tk * omega).transpose(1, 2)
            mass = weighted.sum(dim=-1, keepdim=True)
            ref = 2.0 * (weighted @ hk - mass * (wt @ hk))
            torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def test_gabor_decode_frequency_shift_and_damping_gradients():
    """Decode applies bounded frequency detuning and causal damping with clean gradients."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(11)
    bank = GatedCausalGaborBank(16, 8, min_period=2, max_period=36, num_blocks=8)
    x = torch.randn(2, 72, 16, requires_grad=True)
    t_all = torch.arange(-63.0, 9.0).view(1, -1, 1).expand(2, -1, -1)
    t_q = torch.arange(1.0, 9.0).view(1, -1, 1).expand(2, -1, -1)
    w = torch.ones_like(t_all)

    z_all, anchors, state = bank.encode(x, t_all, w[:, :64], obs_fut=w[:, 64:].bool(), query_steps=t_q)
    assert anchors.shape == (2, 8, 1)
    z_spec = z_all[:, bank.num_blocks :]
    out = bank.decode(z_spec, state, t_q)
    assert out.shape == (2, 8, 16)
    assert torch.isfinite(out).all()

    (out.square().mean() + z_all.square().mean()).backward()
    for name in (
        "freq_shift_head",
        "decay_head",
        "compress",
        "kv",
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
        win = (rel / tau).clamp(min=-30.0, max=0.0).exp() * wk
        wt = win.transpose(1, 2) / win.sum(dim=1, keepdim=True).clamp(min=1e-6).transpose(1, 2)
        for fn, got in ((torch.cos, c_loc[:, k]), (torch.sin, s_loc[:, k])):
            weighted = wt * fn(rel * omega).transpose(1, 2)
            mass = weighted.sum(dim=-1, keepdim=True)
            ref = 2.0 * (weighted @ xk - mass * (wt @ xk))
            torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)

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
    dt_hist = torch.ones_like(t[:, :hist_len])
    dt_hist[1] = 0
    dt_hist[2, :48] = 0
    obs_fut = torch.ones_like(q, dtype=torch.bool)
    obs_fut[1] = False
    obs_fut[2, ::2] = False

    z, anchors, state = bank.encode(x, t, dt_hist, obs_fut=obs_fut, query_steps=q)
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
        x_fut_changed[:, hist_len:, 0] += 10.0
        z_fc, anc_fc, state_fc = bank.encode(x_fut_changed, t, dt_hist, obs_fut=obs_fut, query_steps=q)
        torch.testing.assert_close(anc_fc, anchors)
        torch.testing.assert_close(z_fc[:, : bank.n_hist], z[:, : bank.n_hist])
        torch.testing.assert_close(z_fc[:, bank.num_blocks :], z[:, bank.num_blocks :])
        torch.testing.assert_close(state_fc, state)
        torch.testing.assert_close(z_fc[1], z[1])
        assert not torch.allclose(z_fc[0, bank.n_hist : bank.num_blocks], z[0, bank.n_hist : bank.num_blocks])

        # Permuting future observations and queries leaves future latents and anchors identical.
        perm = torch.tensor([5, 0, 11, 3, 8, 1, 9, 4, 10, 2, 7, 6])
        x_perm = torch.cat((x.detach()[:, :hist_len], x.detach()[:, hist_len:][:, perm]), dim=1)
        t_perm = torch.cat((t[:, :hist_len], q[:, perm]), dim=1)
        z_p, anc_p, _ = bank.encode(x_perm, t_perm, dt_hist, obs_fut=obs_fut[:, perm], query_steps=q[:, perm])
        torch.testing.assert_close(anc_p, anchors)
        torch.testing.assert_close(z_p, z, atol=1e-5, rtol=1e-5)

        # Perturbing the recent tail of history leaves early historical latents strictly unchanged.
        x_pert = x.detach().clone()
        x_pert[:, 48:hist_len, 0] += 5.0
        z_pert, _, _ = bank.encode(x_pert, t, dt_hist, obs_fut=obs_fut, query_steps=q)
        early = anchors[0, : bank.n_hist, 0] < -15.5
        assert early.any()
        torch.testing.assert_close(z[:, : bank.n_hist][:, early], z_pert[:, : bank.n_hist][:, early])


def test_quadrature_preserves_small_and_large_time_intervals():
    from tsicl.temporal import GatedCausalGaborBank

    steps = torch.tensor([-101.03125, -101.0, -100.0, 0.0]).view(1, -1, 1)
    weights = GatedCausalGaborBank._quadrature_dt(steps)
    torch.testing.assert_close(weights.flatten(), torch.tensor([1.0, 0.03125, 1.0, 100.0]))


def test_exponential_weights_integrate_irregular_intervals():
    from tsicl.temporal import GatedCausalGaborBank

    offsets = torch.tensor([-12., -10., 0.], dtype=torch.float64)[:, None]
    dt = torch.tensor([0., 2., 10.], dtype=torch.float64)[:, None]
    tau = torch.tensor([1., 10., 100.], dtype=torch.float64, requires_grad=True)
    weights = GatedCausalGaborBank._exponential_weights(offsets, dt, tau)
    expected = tau * ((offsets / tau).exp() - ((offsets - dt) / tau).exp())
    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(weights.sum(0), tau * (1 - (-12 / tau).exp()))
    weights.sum().backward()
    assert torch.isfinite(tau.grad).all()
