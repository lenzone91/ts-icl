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


def test_load_legacy_abt_export(tmp_path):
    model = Perceiver(PerceiverConfig(d_model=16, nhead=4, d_ff=32, num_latents=12, num_latent_layers=1))
    path = tmp_path / "legacy.ckpt"
    torch.save(
        {
            "extra": {"arch": "perceiver_v6a"},
            "cfg": {**vars(model.cfg), "experiment": "ABT", "phase_checkpoint_threshold": 4096},
            "ema": model.state_dict(),
        },
        path,
    )
    restored = TSICL(path, device="cpu")
    torch.testing.assert_close(restored.forecaster.state_dict(), model.state_dict())
