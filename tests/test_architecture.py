"""Capacity, parameter sharing and the quantile contract before inference postprocessing."""

import pytest
import torch

from tsicl import TSICL, Perceiver, PerceiverConfig
from tsicl.layers import FeedForward, ordered_quantiles


def test_default_scalar_encoder_and_feed_forward_width():
    model = Perceiver(PerceiverConfig())
    assert not hasattr(model, "val_enc")
    assert model.joint[0].in_features == 1
    assert model.joint[0].out_features == 64
    assert model.joint[-1].out_features == model.bank.d_val
    assert all(m.fc1.out_features == 2 * m.fc2.in_features for m in model.modules() if isinstance(m, FeedForward))
    assert all(m.fc1.bias is None and m.fc2.bias is None for m in model.modules() if isinstance(m, FeedForward))


@pytest.mark.parametrize("size, anchor", [(1, 0), (4, 0), (4, 3), (99, 49)])
def test_quantile_gaps_preserve_anchor_and_gradients(size, anchor):
    raw = torch.linspace(-1, 1, size, dtype=torch.bfloat16).requires_grad_()
    pred = ordered_quantiles(raw, anchor, 0.04)
    assert pred.dtype == torch.float32
    assert pred[anchor] == raw[anchor]
    assert (pred.diff() > 0).all()
    pred.sum().backward()
    assert torch.isfinite(raw.grad).all() and (raw.grad != 0).all()


def test_model_training_and_fusion_gradients():
    torch.manual_seed(42)
    model = Perceiver(
        PerceiverConfig(
            d_model=32,
            nhead=4,
            num_latents=12,
            num_latent_layers=1,
            d_ff=64,
        )
    )
    pipe = TSICL.from_model(model, device="cpu")
    history = torch.randn(2, 32, 1)
    cov = torch.randn(2, 3, 38, 1)
    cov[0, :, 32:] = torch.nan
    pred, target = pipe.forward_train(history, torch.randn(2, 6, 1), cov)
    assert torch.isfinite(pred).all()
    assert (pred.diff(dim=-1) >= 0).all()
    (pred - target).square().mean().backward()
    layer = model.lat_blocks[0]
    weights = [model.joint[0].weight, layer.ff.fc1.weight]
    weights.extend(
        [
            layer.channel_attn.qkv.weight,
            layer.latent_attn.qkv.weight,
            model.horizon_read.attn.q_proj.weight,
        ]
    )
    for weight in weights:
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().max() > 0
    _, quantiles = pipe.forecast(history, cov.squeeze(-1).transpose(1, 2), prediction_length=6)
    assert (quantiles.diff(dim=-1) >= 0).all()


@pytest.mark.parametrize("size", [4, 8, 32])
def test_gabor_banks_have_distinct_periods(size):
    model = Perceiver(PerceiverConfig(d_model=16, nhead=4, d_ff=32, num_latents=3 * size))
    periods = 2 * torch.pi / model.bank.omega
    assert periods.shape == (2 * size,)
    assert (periods.diff() > 0).all()
    for period in (7.0, 24.0, 36.0, 168.0, 365.0):
        assert torch.isclose(periods, torch.tensor(period)).sum() == 1


def test_periodic_and_future_binding_gradients():
    torch.manual_seed(42)
    model = Perceiver(
        PerceiverConfig(
            d_model=32,
            nhead=4,
            d_ff=64,
            num_latents=12,
        )
    )
    pipe = TSICL.from_model(model, device="cpu")
    x = torch.randn(2, 64, 1)
    x[0, :-3] = torch.nan
    pred, _ = pipe.forward_train(x, torch.ones(2, 4, 1), torch.randn(2, 2, 68, 1))
    pred.square().mean().backward()
    assert model.periodic_read.weight.grad.abs().max() > 0
    assert model.horizon_read.attn.kv_proj.weight.grad.abs().max() > 0
