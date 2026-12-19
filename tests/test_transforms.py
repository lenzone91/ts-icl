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
    torch.testing.assert_close(
        scaler.denormalize(scaler.normalize(x)), x, equal_nan=True
    )


def test_time_grid_uses_only_history_for_scale():
    ctx, query = TimeGrid.from_coords(
        torch.tensor([0.0, 2.0, 4.0, 10.0]).view(1, -1, 1),
        torch.tensor([12.0, 1.0, 100.0]).view(1, -1, 1),
    )
    torch.testing.assert_close(ctx.flatten(), torch.tensor([-5.0, -4.0, -3.0, 0.0]))
    torch.testing.assert_close(query.flatten(), torch.tensor([1.0, -4.5, 45.0]))


def test_quadrature_preserves_small_and_large_time_intervals():
    from tsicl.temporal import ScalarGabor

    steps = torch.tensor([-101.03125, -101.0, -100.0, 0.0]).view(1, -1, 1)
    weights = ScalarGabor._quadrature_dt(steps)
    torch.testing.assert_close(
        weights.flatten(), torch.tensor([1.0, 0.03125, 1.0, 100.0])
    )


def test_exponential_weights_integrate_irregular_intervals():
    from tsicl.temporal import ScalarGabor

    offsets = torch.tensor([-12.0, -10.0, 0.0], dtype=torch.float64)[:, None]
    dt = torch.tensor([0.0, 2.0, 10.0], dtype=torch.float64)[:, None]
    tau = torch.tensor([1.0, 10.0, 100.0], dtype=torch.float64, requires_grad=True)
    weights = ScalarGabor._exponential_weights(offsets, dt, tau)
    expected = tau * ((offsets / tau).exp() - ((offsets - dt) / tau).exp())
    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(weights.sum(0), tau * (1 - (-12 / tau).exp()))
    weights.sum().backward()
    assert torch.isfinite(tau.grad).all()


@pytest.mark.parametrize("length,count", [(1, 8), (13, 20), (31, 7), (256, 16)])
def test_scalar_scan_matches_direct_causal_integrals(length, count):
    from tsicl.temporal import ScalarGabor

    torch.manual_seed(42)
    bank = ScalarGabor(12, 4)
    t = torch.rand(2, length, 1).cumsum(1)
    t = t - t[:, -1:]
    x = torch.randn(2, 3, length)
    seen = x > -0.5
    seen[0, 1] = False
    actual, valid, ends = bank(x, seen, t, count)
    assert ends[-1] == length - 1 and (ends.diff() > 0).all()
    tau = bank.periods.double() * 4
    dt = bank._quadrature_dt(t).double()
    phase = t.double() * 2 * torch.pi / bank.periods.double()
    for i, end in enumerate(ends):
        w = ((t.double() - t[:, end : end + 1]) / tau).clamp_max(0).exp() * (
            -tau * torch.expm1(-dt / tau)
        )
        w[:, end + 1 :] = 0
        w = w[:, None] * seen[..., None]
        torch.testing.assert_close(valid[:, i], w.sum(2) > 1e-12)
        w = w / w.sum(2, keepdim=True).clamp_min(1e-12)
        mu = (w * x[..., None]).sum(2)
        centered = 2 * w * (x[..., None] - mu.unsqueeze(2))
        ref = torch.stack(
            (
                (centered * phase.cos()[:, None]).sum(2),
                (centered * phase.sin()[:, None]).sum(2),
                mu,
            ),
            -1,
        )
        torch.testing.assert_close(actual[:, i], ref.float(), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("length,count", [(1, 8), (13, 20), (31, 7), (128, 16)])
def test_scalar_scan_laplace_matches_direct_integrals(length, count):
    from tsicl.temporal import ScalarGabor

    torch.manual_seed(7)
    bank = ScalarGabor(12, 4)
    t = torch.rand(2, length, 1).cumsum(1)
    t = t - t[:, -1:]
    x = torch.randn(2, 3, length)
    seen = x > -0.5
    seen[0, 1] = False
    actual, valid, ends = bank(x, seen, t, count, bidirectional=True)
    tau = bank.periods.double() * 4
    dt_l = bank._quadrature_dt(t).double()
    dt_r = bank._quadrature_dt_right(t).double()
    phase = t.double() * 2 * torch.pi / bank.periods.double()
    for i, end in enumerate(ends):
        t_a = t[:, end : end + 1].double()
        w_l = ((t.double() - t_a) / tau).clamp_max(0).exp() * (-tau * torch.expm1(-dt_l / tau))
        w_l[:, end + 1 :] = 0
        w_r = ((t_a - t.double()) / tau).clamp_max(0).exp() * (-tau * torch.expm1(-dt_r / tau))
        w_r[:, : end + 1] = 0
        w = (w_l + w_r)[:, None] * seen[..., None]
        torch.testing.assert_close(valid[:, i], w.sum(2) > 1e-12)
        w = w / w.sum(2, keepdim=True).clamp_min(1e-12)
        mu = (w * x[..., None]).sum(2)
        centered = 2 * w * (x[..., None] - mu.unsqueeze(2))
        ref = torch.stack(
            (
                (centered * phase.cos()[:, None]).sum(2),
                (centered * phase.sin()[:, None]).sum(2),
                mu,
            ),
            -1,
        )
        torch.testing.assert_close(actual[:, i], ref.float(), atol=2e-5, rtol=2e-5)


def test_anchors_are_denser_near_cutoff():
    from tsicl.temporal import ScalarGabor

    edges = ScalarGabor._anchor_edges(4096, 128, torch.device("cpu"))
    spans = edges.diff()
    assert edges[0] == 0 and edges[-1] == 4096
    assert (spans >= 1).all()
    assert spans[-1] == 1
    assert spans[0] > spans[-1] * 10


def test_harmonic_decoder_reconstructs_pure_cosine_and_preserves_query_order():
    from tsicl.temporal import HarmonicDecoder, ScalarGabor

    bank = ScalarGabor(12, 4.0)
    dec = HarmonicDecoder(16, bank.periods, 4.0)
    t = torch.arange(-127.0, 1.0).view(1, 128, 1)
    q = torch.tensor([1.0, 7.0, 3.0, 12.0]).view(1, 4, 1)
    idx = 0
    omega = 2 * torch.pi / bank.periods[idx]
    x = torch.cos(omega * t).transpose(1, 2)  # (1, 1, 128)
    moments, valid, _ = bank(x, torch.ones(1, 1, 128, dtype=torch.bool), t, 16)
    z_cut = torch.zeros(1, 16)
    scalar, feat = dec(z_cut, moments[:, -1, 0], valid[:, -1, 0], q)
    assert scalar.shape == (1, 4, 1) and feat.shape == (1, 4, 16)
    assert torch.isfinite(scalar).all() and torch.isfinite(feat).all()
    scalar_flip, feat_flip = dec(z_cut, moments[:, -1, 0], valid[:, -1, 0], q.flip(1))
    torch.testing.assert_close(scalar, scalar_flip.flip(1))
    torch.testing.assert_close(feat, feat_flip.flip(1))
