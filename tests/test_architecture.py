"""Capacity, parameter sharing and the quantile contract before inference postprocessing."""

import pytest
import torch

from tsicl import TSICL, Perceiver, PerceiverConfig
from tsicl.layers import FeedForward, ScalarValueEncoding, ordered_quantiles


def test_default_budget_and_shared_scalar_basis():
    model = Perceiver(PerceiverConfig())
    assert model.count_parameters() <= 40_000_000
    encoders = [m for m in model.modules() if isinstance(m, ScalarValueEncoding)]
    assert len(encoders) == 4
    assert len({m.mlp[0] for m in encoders}) == 1
    assert len({m.mlp[2] for m in encoders}) == len(encoders)
    assert model.val_enc.mlp[0].out_features == 64
    assert all(m.fc1.out_features == 2 * m.fc2.in_features for m in model.modules() if isinstance(m, FeedForward))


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
    weights = [model.val_enc.mlp[0].weight, model.lat_blocks[0].ff.fc1.weight]
    weights.extend(
        [
            layer.read_past.attn.q_proj.weight,
            layer.read_future.attn.q_proj.weight,
            model.future_encoder.latents,
        ]
    )
    for weight in weights:
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().max() > 0
    _, quantiles = pipe.forecast(history, cov.squeeze(-1).transpose(1, 2), prediction_length=6)
    assert (quantiles.diff(dim=-1) >= 0).all()


@pytest.mark.parametrize("size", [4, 8, 32])
def test_gabor_banks_have_distinct_periods(size):
    model = Perceiver(PerceiverConfig(d_model=16, nhead=4, d_ff=32, num_latents=3 * size))
    periods = 2 * torch.pi / torch.cat((model.high_bank.omega, model.mid_bank.omega))
    assert periods.shape == (2 * size,)
    assert (periods.diff() > 0).all()
    for period in (7.0, 24.0, 36.0, 168.0, 365.0):
        assert torch.isclose(periods, torch.tensor(period)).sum() == 1


def test_phase_and_future_binding_gradients():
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
    captured = []
    handle = model.phase_bank.register_forward_hook(lambda _, args, out: captured.append(out))
    x = torch.randn(2, 64, 1)
    x[0, :-3] = torch.nan
    pred, _ = pipe.forward_train(x, torch.ones(2, 4, 1), torch.randn(2, 2, 68, 1))
    handle.remove()
    assert captured[0][0].count_nonzero() == 0
    pred.square().mean().backward()
    assert model.phase_bank.gate_mlp[-1].weight.grad.abs().max() > 0
    assert model.future_encoder.read_history.attn.kv_proj.weight.grad.abs().max() > 0
