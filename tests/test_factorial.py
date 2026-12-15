"""Experimental V6a combinations use their own explicit checkpoint schema."""

import pytest
import torch

from tsicl import TSICL
from tsicl.ablations import VARIANTS, FactorialConfig, FactorialPerceiver


@pytest.mark.parametrize("experiment", VARIANTS)
def test_factorial(experiment, tmp_path):
    torch.manual_seed(42)
    config = FactorialConfig(
        experiment=experiment,
        d_model=32,
        nhead=4,
        d_ff=64,
        num_latents=24,
        num_latent_layers=1,
    )
    model = FactorialPerceiver(config)
    pipe = TSICL.from_model(model, device="cpu")
    ctx = torch.randn(2, 32, 1)
    ctx[0, -2:] = torch.nan
    cov = torch.randn(2, 2, 40, 1)
    cov[:, 0, 32:] = torch.nan
    future = torch.randn(2, 8, 1)
    pred, target = pipe.forward_train(ctx, future, cov)
    assert torch.isfinite(pred).all() and (pred.diff(dim=-1) >= 0).all()
    (pred - target).square().mean().backward()
    assert model.head[-1].weight.grad.isfinite().all()
    assert hasattr(model, "retrieve") == (
        "B5" in experiment or experiment.startswith("ABT")
    )
    assert hasattr(model, "wave_val_enc") == (
        "A3" not in experiment and not experiment.startswith("ABT")
    )
    if experiment == "ABT+keys":
        assert model.trend_proj.weight.grad.abs().max() > 0
    file = tmp_path / "factorial.ckpt"
    torch.save(pipe.checkpoint_payload(model.state_dict()), file)
    restored = TSICL(file, device="cpu")
    assert restored.forecaster.cfg == config
    torch.testing.assert_close(restored.forward_train(ctx, future + 2, cov)[0], pred)


def test_unknown_combination():
    with pytest.raises(ValueError):
        FactorialConfig(experiment="ABT+B5")


@pytest.mark.parametrize("experiment", ["ABT", "B2+B5", "ABT+keys"])
@pytest.mark.parametrize("case", ["univariate", "past", "mixed", "missing"])
def test_execution_options(experiment, case):
    torch.manual_seed(42)
    model = FactorialPerceiver(
        FactorialConfig(
            experiment=experiment,
            d_model=32,
            nhead=4,
            d_ff=64,
            num_latents=24,
            num_latent_layers=1,
            latent_checkpoint_threshold=1,
            phase_checkpoint_threshold=1,
        )
    )
    pipe = TSICL.from_model(model, device="cpu")
    model.train()
    ctx, future = torch.randn(2, 32, 1), torch.randn(2, 8, 1)
    ctx[1, 7] = torch.nan
    cov = (
        None
        if case == "univariate"
        else torch.randn(2, 2, 32 if case == "past" else 40, 1)
    )
    if case in ("mixed", "missing"):
        cov[:, 0, 32:] = torch.nan
        cov[1, 1, 2] = torch.nan
    if case == "missing":
        cov[0] = torch.nan

    def run():
        model.zero_grad(set_to_none=True)
        pred, target = pipe.forward_train(ctx, future, cov)
        (pred - target).square().mean().backward()
        return pred.detach(), {k: p.grad for k, p in model.named_parameters()}

    ref = run()
    keys = list(model.state_dict())
    for mode in ("no_recompute", "copies", "attention", "combined", "baseline"):
        model.configure_execution(mode)
        torch.testing.assert_close(run(), ref, atol=2e-6, rtol=2e-5)
    assert list(model.state_dict()) == keys
