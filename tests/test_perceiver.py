"""Checkpoint and public pipeline regressions for the retained Perceiver."""

import pytest
import torch

from tsicl import TSICL, Perceiver, PerceiverConfig


@pytest.fixture
def model():
    torch.manual_seed(42)
    config = PerceiverConfig(d_model=32, nhead=4, d_ff=64, num_latents=12, num_latent_layers=1)
    return Perceiver(config)


def test_load_incite_checkpoint_and_forecast(tmp_path, model):
    path = tmp_path / "best.ckpt"
    legacy_config = {**vars(model.cfg), "local_k": 0, "num_local_layers": 0}
    del legacy_config["max_context_length"], legacy_config["max_target_length"]
    torch.save(
        {
            "cfg": legacy_config,
            "ema": model.state_dict(),
            "extra": {"arch": "v332_specialized"},
        },
        path,
    )
    pipe = TSICL(path, device="cpu")
    assert (pipe.max_context_length, pipe.max_target_length) == (8192, 720)
    history = torch.sin(torch.arange(96) / 4)
    point, q = pipe.forecast(history, prediction_length=12, squeeze_output=False)
    assert point.shape == (1, 1, 12, 1)
    assert q.shape == (1, 1, 12, 9)
    assert torch.isfinite(q).all()

    history[12:16] = torch.nan
    cov = torch.randn(108)
    dict_input = {"target": history, "past_covariates": {"x": cov[:96]}, "future_covariates": {"x": cov[96:]}}
    _, dict_q = pipe.forecast([dict_input], prediction_length=12, squeeze_output=False)
    _, tensor_q = pipe.forecast(history, covars=cov.view(1, -1, 1), prediction_length=12, squeeze_output=False)
    torch.testing.assert_close(dict_q, tensor_q)


def test_forward_train_with_irregular_time_and_mixed_covariates(model):
    pipe = TSICL.from_model(model, device="cpu")
    t, h = 96, 12
    history = torch.randn(1, t, 1)
    history[:, 18:25] = torch.nan
    covariates = torch.randn(1, 2, t + h, 1)
    covariates[:, 1, t:] = torch.nan
    times = (torch.arange(t + h, dtype=torch.float32) ** 1.15).view(1, -1, 1)
    times /= times.max()
    preds, target = pipe.forward_train(
        history, torch.randn(1, h, 1), covariates, coords_c=times[:, :t], query_coords=times,
        coords_covar=times,
    )
    assert preds.shape == (1, h, 99)
    (preds - target).abs().mean().backward()
    assert model.head[-1].weight.grad is not None
    assert torch.isfinite(model.head[-1].weight.grad).all()


def test_official_ragged_formats_and_long_horizon(tmp_path, model):
    model.cfg.max_context_length = 24
    model.cfg.max_target_length = 8
    pipe = TSICL.from_model(model, device="cpu")
    path = tmp_path / "custom-limits.ckpt"
    torch.save(pipe.checkpoint_payload(model.state_dict()), path)
    pipe = TSICL(path, device="cpu")
    assert (pipe.max_context_length, pipe.max_target_length) == (24, 8)
    with pytest.raises(ValueError, match="between 1 and 8"):
        pipe.forward_train(torch.zeros(1, 24, 1), torch.zeros(1, 9, 1))
    first = torch.arange(20, dtype=torch.float32).sin()
    second = torch.arange(28, dtype=torch.float32).cos()

    _, q = pipe.forecast(
        [first.numpy(), second.numpy()],
        covars=[first, second],
        prediction_length=12,
        squeeze_output=False,
    )
    for y, pred in zip((first, second), q, strict=True):
        _, expected = pipe.forecast(y, covars=y, prediction_length=12, squeeze_output=False)
        torch.testing.assert_close(pred, expected[0])
        assert pred.shape == (1, 12, 9)


def test_forecast_budget_is_optional(model):
    history = torch.randn(3, 20)
    batches = []
    hook = model.register_forward_pre_hook(lambda module, args: batches.append(args[0].shape[0]))
    try:
        TSICL.from_model(model, device="cpu").forecast(history, prediction_length=4, batch_size=3)
        assert batches == [3]
        batches.clear()
        TSICL.from_model(model, device="cpu", token_budget=48).forecast(history, prediction_length=4, batch_size=3)
        assert batches == [2, 1]
    finally:
        hook.remove()
