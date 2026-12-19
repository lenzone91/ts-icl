"""Checkpoint and public pipeline regressions for the retained Perceiver."""

import pytest
import torch

from tsicl import TSICL, Perceiver, PerceiverConfig


@pytest.fixture
def model():
    torch.manual_seed(42)
    config = PerceiverConfig(
        d_model=32, nhead=4, d_ff=64, num_latents=12, num_latent_layers=1
    )
    return Perceiver(config)


def test_load_incite_checkpoint_and_forecast(tmp_path, model):
    path = tmp_path / "best.ckpt"
    pipe_payload = TSICL.from_model(model, device="cpu").checkpoint_payload(
        model.state_dict()
    )
    torch.save(pipe_payload, path)
    assert pipe_payload["extra"]["arch"] == "gabor_icl_v1"
    pipe = TSICL(path, device="cpu")
    assert (pipe.max_context_length, pipe.max_target_length) == (8192, 720)
    history = torch.sin(torch.arange(96) / 4)
    point, q = pipe.forecast(history, prediction_length=12, squeeze_output=False)
    assert point.shape == (1, 1, 12, 1)
    assert q.shape == (1, 1, 12, 9)
    assert torch.isfinite(q).all()

    history[12:16] = torch.nan
    cov = torch.randn(108)
    dict_input = {
        "target": history,
        "past_covariates": {"x": cov[:96]},
        "future_covariates": {"x": cov[96:]},
    }
    _, dict_q = pipe.forecast([dict_input], prediction_length=12, squeeze_output=False)
    _, tensor_q = pipe.forecast(
        history, covars=cov.view(1, -1, 1), prediction_length=12, squeeze_output=False
    )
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
        history,
        torch.randn(1, h, 1),
        covariates,
        coords_c=times[:, :t],
        query_coords=times,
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
        _, expected = pipe.forecast(
            y, covars=y, prediction_length=12, squeeze_output=False
        )
        torch.testing.assert_close(pred, expected[0])
        assert pred.shape == (1, 12, 9)


def test_forecast_budget_is_optional(model):
    history = torch.randn(3, 20)
    batches = []
    hook = model.register_forward_pre_hook(
        lambda module, args: batches.append(args[0].shape[0])
    )
    try:
        TSICL.from_model(model, device="cpu").forecast(
            history, prediction_length=4, batch_size=3
        )
        assert batches == [3]
        batches.clear()
        TSICL.from_model(model, device="cpu", token_budget=48).forecast(
            history, prediction_length=4, batch_size=3
        )
        assert batches == [2, 1]
    finally:
        hook.remove()


def test_unknown_future_matches_past_only_across_rollout(model):
    model.cfg.max_target_length = 4
    pipe = TSICL.from_model(model, device="cpu")
    history = torch.randn(2, 48, 1)
    past = torch.randn(2, 48, 2)
    padded = torch.cat((past, torch.full((2, 9, 2), torch.nan)), dim=1)
    expected = pipe.forecast(history, past, prediction_length=9)
    actual = pipe.forecast(history, padded, prediction_length=9)
    torch.testing.assert_close(actual, expected)


def test_conditioning_uses_known_values_per_sample(model):
    model.eval()
    history = torch.randn(2, 32, 1)
    coords = torch.arange(36.0).reshape(1, -1, 1).expand(2, -1, -1)
    cov = torch.randn(2, 2, 36, 1)
    cov[0, :, 32:] = torch.nan
    cov[1, 0, 33:] = torch.nan
    cov[1, 1, :32] = torch.nan

    def run(values):
        return model(
            history,
            coords[:, :32],
            coords[:, 32:],
            series_covar=values,
        )

    baseline = run(cov[:, :, :32])
    actual = run(cov)
    torch.testing.assert_close(actual[0], baseline[0])
    # Known future values enter their corresponding queries.
    assert not torch.allclose(actual[1, 1:], baseline[1, 1:])
    # Changing a future-only channel propagates to sample 1 (including adjacent future steps)
    # while leaving sample 0 untouched.
    cov[1, 1, 32] += 100
    changed = run(cov)
    assert not torch.allclose(changed[1, 0], actual[1, 0])
    assert not torch.allclose(changed[1, 1:], actual[1, 1:])
    torch.testing.assert_close(changed[0], actual[0])
    assert not torch.allclose(actual[1, 0], baseline[1, 0])


def test_custom_grid_rejects_misaligned_history(model):
    pipe = TSICL.from_model(model, device="cpu")
    times = torch.arange(36.0).view(1, -1, 1)
    history = times[:, :32]
    cov = times.unsqueeze(1)
    with pytest.raises(ValueError, match="start with coords_c"):
        pipe.forward_train(
            history,
            times[:, 32:],
            cov,
            coords_c=history + 0.5,
            query_coords=times,
            coords_covar=times,
        )
    with pytest.raises(ValueError, match="Covariate coordinates"):
        pipe.forward_train(
            history,
            times[:, 32:],
            cov,
            coords_c=history,
            query_coords=times,
            coords_covar=times + 1,
        )


def test_custom_architecture_checkpoint_and_gradients(tmp_path):
    torch.manual_seed(42)
    config = PerceiverConfig(
        d_model=32,
        nhead=4,
        d_ff=64,
        num_latent_layers=2,
        num_latents=18,
        latent_checkpoint_threshold=0,
    )
    model = Perceiver(config)
    pipe = TSICL.from_model(model, device="cpu")
    assert model.cfg.num_latents == 18
    history = torch.randn(2, 32, 1)
    cov = torch.randn(2, 2, 36, 1)
    target = torch.randn(2, 4, 1)
    preds, _ = pipe.forward_train(history, target, cov)
    preds.square().mean().backward()
    assert torch.isfinite(model.kv.weight.grad).all()
    path = tmp_path / "custom.ckpt"
    torch.save(pipe.checkpoint_payload(model.state_dict()), path)
    restored = TSICL(path, device="cpu")
    assert restored.forecaster.cfg == config
    torch.testing.assert_close(restored.forward_train(history, target, cov)[0], preds)


def test_interleaved_training_grid_after_lookback_crop(model):
    model.cfg.max_context_length = 24
    pipe = TSICL.from_model(model, device="cpu")
    history = torch.randn(1, 32, 1)
    times = torch.arange(32.0).reshape(1, -1, 1)
    queries = torch.tensor([20.5, 15.5, 18.5]).view(1, -1, 1)
    cov = torch.randn(1, 2, 35, 1)
    target = torch.randn_like(queries)

    def predict(indices):
        combined = torch.cat((times, queries[:, indices]), dim=1)
        values = torch.cat((cov[:, :, :32], cov[:, :, 32:][:, :, indices]), dim=2)
        return pipe.forward_train(
            history,
            target[:, indices],
            values,
            coords_c=times,
            query_coords=combined,
            coords_covar=combined,
        )[0]

    perm = [1, 2, 0]
    torch.testing.assert_close(predict(perm), predict([0, 1, 2])[:, perm])


def test_incompatible_quantile_head_is_rejected(tmp_path, model):
    path = tmp_path / "incompatible.ckpt"
    torch.save(
        {
            "cfg": {**vars(model.cfg), "monotone_quantiles": False},
            "ema": model.state_dict(),
            "extra": {"arch": "gabor_icl_v1"},
        },
        path,
    )
    with pytest.raises(ValueError, match="Incompatible experimental"):
        TSICL(path, device="cpu")


def test_channel_permutation_and_history_isolation(model):
    pipe = TSICL.from_model(model.eval(), device="cpu")
    history = torch.randn(2, 64, 1)
    cov = torch.randn(2, 3, 72, 1)
    cov[:, 2, 64:] = torch.nan
    cov[0, 0, 65] = torch.nan

    def predict(values):
        return pipe._predict(pipe._prepare(history, values, 8, 48))

    reference = predict(cov)
    torch.testing.assert_close(reference, predict(cov[:, [2, 0, 1]]))
    scenario = cov.clone()
    scenario[:, :2, 64:] = cov[:, [1, 0], 64:]
    assert not torch.allclose(reference, predict(scenario))
    a = pipe._prepare(history, cov, 8, 48)
    b = pipe._prepare(history, scenario, 8, 48)

    def historical_keys(data):
        seen = []
        hook = model.kv.register_forward_hook(lambda _, args, out: seen.append(out))
        pipe._predict(data)
        hook.remove()
        return seen[0]

    # Future covariates now flow through the Laplace scan into anchor keys, so swapping
    # future channels changes the anchor cache while leaving target predictions invariant
    # to joint past+future channel permutations.
    assert not torch.allclose(historical_keys(a), historical_keys(b))


@pytest.mark.parametrize(
    "arch",
    [
        "perceiver_abt",
        "perceiver_factorial",
        "perceiver",
        "perceiver_v4",
        "perceiver_v5",
        "perceiver_v6a",
    ],
)
def test_reject_older_weights(tmp_path, arch):
    path = tmp_path / "v3.ckpt"
    torch.save({"cfg": {"num_latents": 96}, "ema": {}, "extra": {"arch": arch}}, path)
    with pytest.raises(ValueError, match="Gabor ICL"):
        TSICL(path, device="cpu")


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_sparse_channels_have_finite_gradients_and_empty_channels_are_neutral(device):
    torch.manual_seed(42)
    model = Perceiver(
        PerceiverConfig(
            d_model=64, nhead=4, d_ff=128, num_latents=24, num_latent_layers=2
        )
    )
    pipe = TSICL.from_model(model, device=device)
    history = torch.randn(2, 64, 1, device=device)
    labels = torch.randn(2, 96, 1, device=device)
    cov = torch.full((2, 3, 160, 1), torch.nan, device=device)
    cov[1, 0, 63] = 1
    cov[1, 1] = torch.randn(160, 1, device=device)
    pred, _ = pipe.forward_train(history, labels, cov)
    pred.square().mean().backward()
    assert all(
        torch.isfinite(w.grad).all() for w in model.parameters() if w.grad is not None
    )
    with torch.no_grad():
        solo, _ = pipe.forward_train(history[:1], labels[:1])
    tol = 0.03 if device == "cuda" else 1e-5
    torch.testing.assert_close(pred[:1], solo, rtol=tol, atol=tol)


def test_temporal_read_does_not_use_target_labels(model):
    pipe = TSICL.from_model(model, device="cpu")
    history = torch.randn(2, 40, 1)
    cov = torch.randn(2, 2, 48, 1)
    cov[:, 0, 40:] = torch.nan
    cov[:, 1, 42] = torch.nan
    pred, _ = pipe.forward_train(history, torch.randn(2, 8, 1), cov)
    other, _ = pipe.forward_train(history, torch.zeros(2, 8, 1), cov)
    changed = cov.clone()
    changed[:, 1, 41] += 5
    scenario, _ = pipe.forward_train(history, torch.zeros(2, 8, 1), changed)
    torch.testing.assert_close(pred, other)
    assert not torch.allclose(pred[:, 1], scenario[:, 1])
    # Adjacent future queries (both before and after) receive the updated future covariate via Laplace anchors.
    assert not torch.allclose(pred[:, 2:], scenario[:, 2:])
    assert not torch.allclose(pred[:, 0], scenario[:, 0])


def test_future_only_forecast_matches_nan_padded_tensor(model):
    pipe = TSICL.from_model(model, device="cpu")
    history = torch.randn(32)
    future = torch.randn(8)
    sample = {"target": history, "future_covariates": {"weather": future}}
    _, actual = pipe.forecast([sample], prediction_length=8)
    padded = torch.cat((torch.full_like(history, torch.nan), future))
    _, expected = pipe.forecast(
        history, covars=padded.view(1, -1, 1), prediction_length=8
    )
    torch.testing.assert_close(actual, expected)
    _, solo = pipe.forecast(history, prediction_length=8)
    assert not torch.allclose(actual, solo)


@pytest.mark.parametrize("horizon", [1, 8])
def test_constant_future_only_keeps_level(model, horizon):
    pipe = TSICL.from_model(model, device="cpu")
    history = torch.randn(32)

    def predict(level):
        sample = {
            "target": history,
            "future_covariates": {"x": torch.full((horizon,), level)},
        }
        return pipe.forecast([sample], prediction_length=horizon)[1]

    assert not torch.allclose(predict(0.0), predict(5.0))


def test_observation_masks_are_independent_across_channels(model):
    pipe = TSICL.from_model(model, device="cpu")
    history = torch.tensor([1.0, torch.nan, 0.0, 3.0]).view(1, 4, 1)
    cov = torch.full((1, 3, 6, 1), torch.nan)
    cov[0, 0, 1] = 0  # Observed even though the target is missing here.
    cov[0, 1, 5] = 2  # Future-only channel. The last channel stays empty.
    data = pipe._prepare(history, cov, 2, 4)
    assert data.series[0, 1].isnan().all()
    masks = []
    with model.blocks[0].register_forward_pre_hook(
        lambda _, args: masks.extend((args[1][0][2], args[1][1][2], args[2][2]))
    ):
        pred = pipe._predict(data)
    assert pred.isfinite().all()
    target_mask, cov_mask, future_mask = masks
    # 4 past anchors for target (1 channel), 6 total anchors for 3 covariates.
    assert target_mask.view(4, 1, -1)[:, 0, 0].tolist() == [True, False, True, True]
    assert cov_mask.view(6, 3, -1)[:4, :, 0].T.tolist() == [
        [False, True, False, False],
        [False, False, False, False],
        [False, False, False, False],
    ]
    # On future anchors, only the future-observed covariate (covariate 1, i.e. channel 2) is active.
    assert cov_mask.view(6, 3, -1)[4:, 0].any().item() is False
    assert cov_mask.view(6, 3, -1)[4:, 1].any().item() is True
    assert future_mask.T.tolist() == [[False, False], [False, True], [False, False]]

    # Direct callers pass raw tensors with NaN at missing positions (no separate mask).
    actual = model(
        data.series,
        data.coords,
        data.future_coords,
        series_covar=data.covariates,
    )
    torch.testing.assert_close(actual, pred)


def test_long_default_grid_has_exact_unit_steps(model):
    pipe = TSICL.from_model(model, device="cpu")
    batch = pipe._prepare(torch.randn(1, 8192, 1), None, 720, 8192)
    torch.testing.assert_close(
        batch.coords.flatten(), torch.arange(-8191.0, 1.0), atol=0, rtol=0
    )
    torch.testing.assert_close(
        batch.future_coords.flatten(), torch.arange(1.0, 721.0), atol=0, rtol=0
    )


@pytest.mark.parametrize("step", [1, 60])
@pytest.mark.parametrize("dtype", [torch.float64, torch.int64])
def test_unix_grid_matches_relative_forecast(model, step, dtype):
    from tsicl.temporal import TimeGrid

    grid = torch.arange(36, dtype=dtype).view(1, -1, 1)
    unix = 1_700_000_000 + grid * step
    context, queries = TimeGrid.from_coords(unix[:, :32], unix[:, 32:])
    torch.testing.assert_close(torch.cat((context, queries), 1), grid.float() - 31)
    x = torch.randn(1, 32, 1)
    expected = model(x, grid[:, :32].float(), grid[:, 32:].float())
    actual = model(x, unix[:, :32], unix[:, 32:])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
