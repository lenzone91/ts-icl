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
    torch.testing.assert_close(ctx.steps.flatten(), torch.tensor([-5.0, -4.0, -3.0, 0.0]))
    torch.testing.assert_close(query.steps.flatten(), torch.tensor([1.0, -4.5, 45.0]))
    torch.testing.assert_close(query.normalized.flatten(), torch.tensor([0.2, -0.9, 2.0]))


def test_pooled_gabor_projection_matches_per_timestamp_projection():
    """Compare coefficients and gradients against explicit per-timestamp linear projection."""
    from tsicl.temporal import GatedCausalGaborBank

    torch.manual_seed(42)
    bank = GatedCausalGaborBank(16, 8, min_period=2, max_period=36)
    x = torch.randn(2, 57, 16, requires_grad=True)
    t = torch.arange(-40.0, 17.0).view(1, -1, 1).expand(2, -1, -1)
    w = (torch.rand_like(t) > 0.2).float()
    y = torch.randn_like(t)
    _, state = bank.encode(x, t, w, y)
    omega = bank.omega[None, None, :]
    tau = (2 * torch.pi / omega) * bank.raw_q.exp().clamp(2, 24)
    win = (t / tau).clamp(-30, 0).exp() * w
    wt = (win / win.sum(dim=1, keepdim=True)).transpose(1, 2)
    projected = bank.in_proj(bank.in_norm(x))
    ts = t / 1000
    mt, my = wt @ ts, wt @ y
    slope = (((wt @ (ts * y)) - mt * my) / ((wt @ ts.square()) - mt.square()).clamp_min(1e-6)).clamp(-50, 50)
    expected = []
    scalar = []
    for fn in (torch.cos, torch.sin):
        weighted = wt * fn(t * omega).transpose(1, 2)
        mass = weighted.sum(dim=-1, keepdim=True)
        expected.append(2 * (weighted @ projected - mass * (wt @ projected)))
        scalar.append(2 * (weighted @ y - mass * my - slope * (weighted @ ts - mass * mt)))
    reference = tuple(expected + scalar)
    torch.testing.assert_close(state, reference, atol=1e-5, rtol=1e-4)
    inputs = (x, bank.in_proj.weight, bank.raw_q)

    def grads(outputs):
        return torch.autograd.grad(sum(o.square().sum() for o in outputs), inputs)

    torch.testing.assert_close(grads(state), grads(reference), atol=1e-5, rtol=1e-4)
