"""Checkpoint and public pipeline regressions for the retained Perceiver."""

import pytest
import torch

from tsicl import TSICL, PerceiverIOConfig, SpecializedLatentPerceiverV332


@pytest.fixture
def model():
    torch.manual_seed(42)
    config = PerceiverIOConfig(d_model=32, nhead=4, d_ff=64, num_latents=12, num_latent_layers=1)
    return SpecializedLatentPerceiverV332(config)


def test_load_incite_checkpoint_and_forecast(tmp_path, model):
    path = tmp_path / "best.ckpt"
    torch.save(
        {
            "cfg": {**vars(model.cfg), "local_k": 0, "num_local_layers": 0},
            "ema": model.state_dict(),
            "extra": {"arch": "v332_specialized"},
        },
        path,
    )
    pipe = TSICL(path, device="cpu")
    history = torch.sin(torch.arange(96) / 4)
    point, q = pipe.forecast(history, prediction_length=12, squeeze_output=False)
    assert point.shape == (1, 1, 12, 1)
    assert q.shape == (1, 1, 12, 9)
    assert torch.isfinite(q).all()

    history[12:16] = torch.nan
    point, _ = pipe.impute(history, replace_by_gt=True, squeeze_output=False)
    assert torch.isfinite(point).all()
    torch.testing.assert_close(point[0, 0, :12, 0], history[:12])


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
