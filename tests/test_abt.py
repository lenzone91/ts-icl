"""Regression tests for the combined ABT run."""

import pytest
import torch

from tsicl import TSICL, Perceiver, PerceiverConfig


@pytest.mark.parametrize("num_latents", [97, 98])
def test_num_latents_must_be_divisible_by_three(num_latents):
    with pytest.raises(ValueError, match="num_latents must be divisible by 3"):
        PerceiverConfig(num_latents=num_latents)


def test_abt_capacity_and_branches():
    model = Perceiver(PerceiverConfig())
    assert model.count_parameters() == 22_621_664
    assert (model.m_low, model.m_spec) == (32, 64)
    assert (model.bank.n_global, model.bank.n_recent, model.bank.n_fut) == (12, 12, 8)
    for name in (
        "val_enc",
        "trend_proj",
        "low_time_enc",
        "wave_val_enc",
        "phase_bank",
        "ema_anchor",
        "value_memory",
        "low_enc",
        "low_latents",
        "mid_bank",
        "high_bank",
    ):
        assert not hasattr(model, name)


def test_abt_mixed_channels_and_checkpoint(tmp_path):
    torch.manual_seed(42)
    model = Perceiver(PerceiverConfig(d_model=32, nhead=4, d_ff=64, num_latents=24, num_latent_layers=1))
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
    for block in (model.joint, model.retrieve, model.periodic_read, model.bank):
        grads = [p.grad for p in block.parameters() if p.grad is not None]
        assert all(g.isfinite().all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)

    path = tmp_path / "abt.ckpt"
    torch.save(pipe.checkpoint_payload(model.state_dict()), path)
    restored = TSICL(path, device="cpu")
    assert restored.forecaster.cfg == model.cfg
    actual, _ = restored.forward_train(history, labels + 10, cov[:, [2, 0, 1]])
    torch.testing.assert_close(actual, pred)


@pytest.mark.parametrize("arch", ["perceiver_v6a", "perceiver_factorial"])
def test_load_campaign_abt_export(tmp_path, arch):
    model = Perceiver(PerceiverConfig(d_model=16, nhead=4, d_ff=32, num_latents=12, num_latent_layers=1))
    path = tmp_path / "legacy.ckpt"
    torch.save(
        {
            "extra": {"arch": arch},
            "cfg": {**vars(model.cfg), "experiment": "ABT", "phase_checkpoint_threshold": 4096},
            "ema": model.state_dict(),
        },
        path,
    )
    restored = TSICL(path, device="cpu")
    torch.testing.assert_close(restored.forecaster.state_dict(), model.state_dict())


def test_reject_other_campaign_architectures(tmp_path):
    path = tmp_path / "other.ckpt"
    torch.save({"extra": {"arch": "perceiver_factorial"}, "cfg": {"experiment": "B2+B5"}}, path)
    with pytest.raises(ValueError, match="exp/dag-v15-ddp"):
        TSICL(path, device="cpu")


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
    model = Perceiver(PerceiverConfig(d_model=32, nhead=4, d_ff=64, num_latents=12, num_latent_layers=1)).eval()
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
