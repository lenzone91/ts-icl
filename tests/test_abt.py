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
    assert model.count_parameters() == 26_795_135
    assert (model.m_low, model.m_mid, model.m_high) == (32, 32, 32)
    for name in ("trend_proj", "low_time_enc", "wave_val_enc", "phase_bank", "ema_anchor", "value_memory"):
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
    for block in (model.joint, model.retrieve, model.periodic_read, model.mid_bank, model.high_bank):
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
