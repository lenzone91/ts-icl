"""End-to-end tests for Gabor ICL."""

import pytest
import torch

from tsicl import TSICL, Perceiver, PerceiverConfig


def test_mixed_channels_and_checkpoint(tmp_path):
    torch.manual_seed(42)
    model = Perceiver(
        PerceiverConfig(
            d_model=32, nhead=4, d_ff=64, num_latents=24, num_latent_layers=1
        )
    )
    pipe = TSICL.from_model(model, device="cpu")
    history = torch.randn(2, 48, 1)
    history[0, -2:] = torch.nan
    cov = torch.randn(2, 3, 56, 1)
    cov[:, 0, 48:] = torch.nan
    cov[0, 1] = torch.nan
    labels = torch.randn(2, 8, 1)
    pred, target = pipe.forward_train(history, labels, cov)
    assert torch.isfinite(pred).all() and (pred.diff(dim=-1) >= 0).all()
    (pred - target).square().mean().backward()
    for block in (model.raw, model.gabor, model.signature, model.kv, model.time):
        grads = [p.grad for p in block.parameters() if p.grad is not None]
        assert all(g.isfinite().all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)

    path = tmp_path / "gabor.ckpt"
    torch.save(pipe.checkpoint_payload(model.state_dict()), path)
    restored = TSICL(path, device="cpu")
    assert restored.forecaster.cfg == model.cfg
    actual, _ = restored.forward_train(history, labels + 10, cov[:, [2, 0, 1]])
    torch.testing.assert_close(actual, pred)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_cpu_prevalidation_preserves_training(device):
    torch.manual_seed(42)
    model = Perceiver(
        PerceiverConfig(
            d_model=32, nhead=4, d_ff=64, num_latents=24, num_latent_layers=1
        )
    )
    pipe = TSICL.from_model(model, device=device)
    x = torch.randn(2, 32, 1)
    x[0, 2] = torch.nan
    cov = torch.randn(2, 2, 40, 1)
    cov[0, 1, 32:] = torch.nan
    grid = torch.rand(2, 40, 1).cumsum(1)
    ctx = grid[:, :32]
    pipe.validate_training_grid(x, ctx, grid, grid, cov, 32)
    y = torch.randn(2, 8, 1, device=device)

    def run(checked):
        model.zero_grad(set_to_none=True)
        pred, target = pipe.forward_train(
            x.to(device),
            y,
            cov.to(device),
            coords_c=ctx.to(device),
            query_coords=grid.to(device),
            coords_covar=grid.to(device),
            _prevalidated=checked,
        )
        (pred - target).square().mean().backward()
        return (
            pred.detach(),
            target,
            {
                k: v.grad.clone()
                for k, v in model.named_parameters()
                if v.grad is not None
            },
        )

    torch.testing.assert_close(run(False), run(True), rtol=0, atol=0)
    with pytest.raises(ValueError, match="observed target"):
        pipe.validate_training_grid(x.fill_(torch.nan), ctx, grid, grid, cov, 32)
    with pytest.raises(ValueError, match="align"):
        pipe.validate_training_grid(x, ctx, grid, grid + 1, cov, 32)


def test_perceiver_forward_handles_raw_scale_and_offset():
    torch.manual_seed(42)
    model = Perceiver(
        PerceiverConfig(
            d_model=32, nhead=4, d_ff=64, num_latents=12, num_latent_layers=1
        )
    ).eval()
    coords = torch.arange(32.0).view(1, -1, 1)
    future_coords = torch.arange(32.0, 36.0).view(1, -1, 1)
    raw = 10_000.0 + 50.0 * torch.sin(coords / 3.0)
    raw[0, 5] = torch.nan
    out = model(raw, coords, future_coords)
    assert out.shape == (1, 4, 99)
    assert torch.isfinite(out).all()
    assert (out.diff(dim=-1) >= 0).all()
    # Predictions should be back in raw units around the 10_000 offset.
    assert out.mean().item() > 5_000.0


def test_extreme_future_covariate_jump_keeps_finite_bounded_gradients():
    torch.manual_seed(0)
    model = Perceiver(
        PerceiverConfig(
            d_model=32, nhead=4, d_ff=64, num_latents=16, num_latent_layers=2
        )
    )
    series = torch.randn(2, 64, 1)
    cov = torch.zeros(2, 2, 80, 1)
    cov[:, 0, :64] = torch.randn(2, 64, 1) * 2e-6
    cov[:, 0, 64:] = 1e4
    coords = torch.arange(-63.0, 1.0).view(1, 64, 1).expand(2, 64, 1)
    fcoords = torch.arange(1.0, 17.0).view(1, 16, 1).expand(2, 16, 1)
    labels = torch.randn(2, 16, 1)
    pred, target = model(
        series, coords, fcoords, series_covar=cov, labels=labels, return_asinh=True
    )
    (pred - target).abs().mean().backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e12).item()
    assert torch.isfinite(pred).all()
    assert gnorm < 100.0


def test_channel_stats_distinguish_correlated_and_anticorrelated_covariates():
    t = torch.linspace(0, 20, 64)
    y = torch.sin(t)
    x = torch.stack((y, y, -y, torch.zeros_like(y)), dim=0).unsqueeze(0)  # (1, 4, 64)
    seen = torch.ones_like(x, dtype=torch.bool)
    seen[0, 3] = False
    stats = Perceiver._channel_stats(x, seen)
    assert stats.shape == (1, 4, 4)
    torch.testing.assert_close(stats[0, 1, 0], torch.tensor(1.0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stats[0, 2, 0], torch.tensor(-1.0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stats[0, 3, 0], torch.tensor(0.0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stats[0, 3, 3], torch.tensor(0.0), atol=1e-5, rtol=1e-5)


def test_direct_retrieval_receives_gradients_and_stays_neutral_without_future_covs():
    torch.manual_seed(0)
    model = Perceiver(
        PerceiverConfig(
            d_model=32, nhead=4, d_ff=64, num_latents=16, num_latent_layers=2
        )
    )
    series = torch.randn(2, 48, 1)
    cov = torch.randn(2, 2, 56, 1)
    coords = torch.arange(-47.0, 1.0).view(1, 48, 1).expand(2, 48, 1)
    fcoords = torch.arange(1.0, 9.0).view(1, 8, 1).expand(2, 8, 1)
    labels = torch.randn(2, 8, 1)
    pred, target = model(
        series, coords, fcoords, series_covar=cov, labels=labels, return_asinh=True
    )
    (pred - target).abs().mean().backward()
    grads = [p.grad for p in model.retrieval.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)
    assert any(g.abs().max() > 0 for g in grads)
