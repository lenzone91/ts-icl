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
    _, _, state = bank.encode(x, t, w)
    omega = bank.omega[None, None, :]
    tau = (2 * torch.pi / omega) * bank.raw_q.exp().clamp(2, 24)
    win = (t / tau).clamp(-30, 0).exp() * w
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


def test_semigroup_block_projections_match_naive_causal_anchors():
    """Verify all B causal block windows match explicit per-anchor exponential Gabor sums."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(7)
    bank = GatedCausalGaborBank(12, 6, min_period=2, max_period=36, num_blocks=4)
    hist_len, fut_len = 37, 9
    x = torch.randn(2, hist_len + fut_len, 12)
    t = torch.arange(-float(hist_len - 1), float(fut_len + 1)).view(1, -1, 1).expand(2, -1, -1)
    w = (torch.rand_like(t) > 0.15).float()

    h = bank.in_norm(x)
    omega = bank.omega.float().view(1, 1, bank.M)
    tau = ((2.0 * torch.pi / omega) * bank.raw_q.exp().clamp(2.0, 24.0).view(1, 1, bank.M)).clamp(min=1.0)
    c_all, s_all, mu_all, _, _ = bank._causal_block_projections(
        h, t.float(), w.float(), omega, tau, history_length=hist_len
    )

    # Naive reference over each of the B block anchors (same segment layout as _causal_block_projections).
    seg = (hist_len + bank.num_blocks - 1) // bank.num_blocks
    pad = bank.num_blocks * seg - hist_len
    t_hist = torch.cat([t[:, :1].expand(2, pad, 1), t[:, :hist_len]], dim=1)
    w_hist = torch.nn.functional.pad(w[:, :hist_len], (0, 0, pad, 0))
    h_hist = torch.nn.functional.pad(h[:, :hist_len], (0, 0, pad, 0))
    t_eff = t_hist.clamp_max(0.0).view(2, bank.num_blocks, seg, 1)
    anchors = t_eff.amax(dim=2).squeeze(-1)  # (2, B)

    for k in range(bank.num_blocks):
        end_idx = (k + 1) * seg
        if k == bank.num_blocks - 1:
            tk = torch.cat([t_hist, t[:, hist_len:]], dim=1)
            wk = torch.cat([w_hist, w[:, hist_len:]], dim=1)
            hk = torch.cat([h_hist, h[:, hist_len:]], dim=1)
        else:
            tk = t_hist[:, :end_idx]
            wk = w_hist[:, :end_idx]
            hk = h_hist[:, :end_idx]
        t_anc = anchors[:, k].view(2, 1, 1)
        win = ((tk.clamp_max(0.0) - t_anc) / tau).clamp(min=-30.0, max=0.0).exp() * wk
        denom = win.sum(dim=1, keepdim=True).clamp(min=1e-6).transpose(1, 2)
        wt = win.transpose(1, 2) / denom
        torch.testing.assert_close(mu_all[:, k], wt @ hk, atol=1e-4, rtol=1e-4)
        for idx, (fn, got) in enumerate(((torch.cos, c_all[:, k]), (torch.sin, s_all[:, k]))):
            weighted = wt * fn(tk * omega).transpose(1, 2)
            mass = weighted.sum(dim=-1, keepdim=True)
            ref = 2.0 * (weighted @ hk - mass * (wt @ hk))
            torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def test_gabor_decode_frequency_shift_and_damping_gradients():
    """Decode applies bounded frequency detuning and causal damping with clean gradients."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(11)
    bank = GatedCausalGaborBank(16, 8, min_period=2, max_period=36, num_blocks=4)
    x = torch.randn(2, 64, 16, requires_grad=True)
    t_ctx = torch.arange(-63.0, 1.0).view(1, -1, 1).expand(2, -1, -1)
    t_q = torch.arange(1.0, 33.0).view(1, -1, 1).expand(2, -1, -1)
    w = torch.ones_like(t_ctx)

    z_all, _, state = bank.encode(x, t_ctx, w, history_length=64)
    z_spec = z_all[:, bank.num_blocks :]
    out = bank.decode(z_spec, state, t_q)
    assert out.shape == (2, 32, 16)
    assert torch.isfinite(out).all()

    (out.square().mean() + z_all.square().mean()).backward()
    for name in ("freq_shift_head", "decay_head", "compress", "kv", "out_proj", "pair_proj", "in_proj"):
        mod = getattr(bank, name)
        assert mod.weight.grad is not None
        assert torch.isfinite(mod.weight.grad).all()
        assert mod.weight.grad.abs().max() > 0
    for param in (bank.q_time, bank.q_freq):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().max() > 0


def test_gabor_anchor_phase_recentering_matches_local_frame():
    """Verify recentered (c_loc, s_loc) match direct projections in (t - t_anchor) and are shift-invariant."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(19)
    bank = GatedCausalGaborBank(16, 6, min_period=2, max_period=36, num_blocks=4)
    hist_len = 32
    x = torch.randn(2, hist_len, 16)
    t = torch.arange(-float(hist_len - 1), 1.0).view(1, -1, 1).expand(2, -1, -1)
    w = (torch.rand_like(t) > 0.1).float()
    omega = bank.omega.float().view(1, 1, bank.M)
    tau = ((2.0 * torch.pi / omega) * bank.raw_q.exp().clamp(2.0, 24.0).view(1, 1, bank.M)).clamp(min=1.0)

    c_all, s_all, _, anchors, _ = bank._causal_block_projections(x, t, w, omega, tau, history_length=hist_len)
    c_loc, s_loc = bank._recenter_phase(c_all, s_all, anchors, omega)

    # Compare against explicit local-frame projections at each anchor.
    seg = hist_len // bank.num_blocks
    for k in range(bank.num_blocks):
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
    c_s, s_s, _, anc_s, _ = bank._causal_block_projections(x, t + shift, w, omega, tau, history_length=hist_len)
    c_loc_s, s_loc_s = bank._recenter_phase(c_s, s_s, anc_s, omega)
    torch.testing.assert_close(c_loc, c_loc_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_loc, s_loc_s, atol=1e-4, rtol=1e-4)


def test_axial_gabor_causality_and_empty_channel_safety():
    """Earlier temporal latents are strictly causal, and empty channels stay finite."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(23)
    bank = GatedCausalGaborBank(32, 16, num_blocks=8).eval()
    x = torch.randn(3, 64, 32, requires_grad=True)
    t = torch.arange(-63.0, 1.0).view(1, -1, 1).expand(3, -1, -1)
    w = torch.ones_like(t)
    w[1] = 0.0  # Completely empty channel.
    w[2, :48] = 0.0  # Channel observed only in the last quarter of history.

    z, anchors, state = bank.encode(x, t, w, history_length=64)
    assert z.shape == (3, 24, 32)
    assert torch.isfinite(z).all() and all(torch.isfinite(s).all() for s in state)
    (z.square().mean() + sum(s.square().mean() for s in state)).backward()
    assert torch.isfinite(x.grad).all()

    with torch.no_grad():
        x_pert = x.detach().clone()
        x_pert[:, 48:] += 5.0
        z_pert, _, _ = bank.encode(x_pert, t, w, history_length=64)
        early = anchors[0, :, 0] < -15.5
        assert early.any()
        torch.testing.assert_close(z[:, : bank.num_blocks][:, early], z_pert[:, : bank.num_blocks][:, early])
