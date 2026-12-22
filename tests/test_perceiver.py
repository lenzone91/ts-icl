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
    assert pipe_payload["extra"]["arch"] == "perceiver_abt"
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


def test_conditioning_uses_whole_known_trajectory_per_sample(model):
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
    # A single known time can inform other steps via the shared latents.
    assert not torch.allclose(actual[1, 1:], baseline[1, 1:])
    # Varying future-only channels are standardized, so alter the profile rather than adding a constant.
    cov[1, 1, 32] += 100
    assert not torch.allclose(run(cov)[1], actual[1])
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
    assert torch.isfinite(model.horizon_read.attn.kv_proj.weight.grad).all()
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
            "extra": {"arch": "perceiver_abt"},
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
    _, norm_a, _, _, _ = model._normalize(a.series, a.coords, a.covariates)
    _, norm_b, _, _, _ = model._normalize(b.series, b.coords, b.covariates)
    torch.testing.assert_close(norm_a[:, :, :48], norm_b[:, :, :48])


@pytest.mark.parametrize(
    "arch", ["perceiver", "perceiver_v4", "perceiver_v5", "perceiver_v6a"]
)
def test_reject_older_weights(tmp_path, arch):
    path = tmp_path / "v3.ckpt"
    torch.save({"cfg": {"num_latents": 96}, "ema": {}, "extra": {"arch": arch}}, path)
    with pytest.raises(ValueError, match="Perceiver ABT"):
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
    seen = []
    hook = model.horizon_read.register_forward_pre_hook(
        lambda module, args: seen.append(args)
    )
    pred, _ = pipe.forward_train(history, torch.randn(2, 8, 1), cov)
    other, _ = pipe.forward_train(history, torch.zeros(2, 8, 1), cov)
    changed = cov.clone()
    changed[:, 1, 41] += 5
    pipe.forward_train(history, torch.zeros(2, 8, 1), changed)
    hook.remove()
    torch.testing.assert_close(pred, other)
    decoded, valid, temporal = seen[0]
    assert decoded.shape == (2, 3, 8, 32) and valid.all()
    assert temporal.shape == (2, 2, 8, 32)
    assert not torch.allclose(decoded[:, 2], seen[2][0][:, 2])
    assert temporal[:, 1, 2].count_nonzero() == 0
    assert not torch.allclose(temporal[:, 1, 1], seen[2][2][:, 1, 1])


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
    with (
        model.bank.register_forward_pre_hook(
            lambda _, args: masks.append(args[2].squeeze(-1) > 0)
        ),
        model.lat_blocks[0].register_forward_pre_hook(
            lambda _, args: masks.append(args[1])
        ),
    ):
        pred = pipe._predict(data)
    assert pred.isfinite().all()
    assert masks[0].tolist() == [
        [True, False, True, True, False, False],
        [False, True, False, False, False, False],
        [False, False, False, False, False, True],
        [False, False, False, False, False, False],
    ]
    assert masks[1].tolist() == [[True, True, True, False]]

    # Direct callers pass raw tensors with NaN at missing positions (no separate mask).
    actual = model(
        data.series,
        data.coords,
        data.future_coords,
        series_covar=data.covariates,
    )
    torch.testing.assert_close(actual, pred)


def test_fourier_innovation_ridge_invariants_and_regime_break(tmp_path):
    torch.manual_seed(0)
    default_cfg = PerceiverConfig()
    assert default_cfg.max_context_length == 8192
    assert default_cfg.ridge_windows == [32, 256, 2048]
    assert not hasattr(default_cfg, "innovation_ridge")
    assert not hasattr(default_cfg, "ridge_usable_only")
    assert not hasattr(default_cfg, "per_channel_dt")
    assert not hasattr(default_cfg, "ridge_direct")

    cfg = PerceiverConfig(
        d_model=32,
        nhead=4,
        d_ff=64,
        num_latents=12,
        num_latent_layers=1,
        ridge_windows=(32, 256, 2048),
    )
    model = Perceiver(cfg)
    assert model.innovation_ridge is not None
    assert model.innovation_ridge.num_features == 25
    pipe = TSICL.from_model(model, device="cpu")

    # 1. NaN-padded future covariates must match past-only bit-for-bit.
    history = torch.randn(2, 64, 1)
    past = torch.randn(2, 64, 2)
    padded = torch.cat((past, torch.full((2, 8, 2), torch.nan)), dim=1)
    torch.testing.assert_close(
        pipe.forecast(history, padded, prediction_length=8),
        pipe.forecast(history, past, prediction_length=8),
    )

    # 2. Permutation invariance, gradients, and checkpoint roundtrip.
    t = torch.arange(136.0).view(1, -1, 1)
    x1 = torch.randn(1, 136, 1)
    x2 = torch.randn(1, 136, 1)
    distractor = torch.randn(1, 136, 1)
    y = 0.5 * torch.sin(2 * torch.pi * t / 24.0) + 1.5 * x1 - 1.0 * x2
    cov = torch.stack((x1, x2, distractor), dim=1)
    base = model(y[:, :128], t[:, :128], t[:, 128:], series_covar=cov)
    perm = model(y[:, :128], t[:, :128], t[:, 128:], series_covar=cov[:, [2, 0, 1]])
    torch.testing.assert_close(perm, base, atol=1e-4, rtol=1e-4)

    pred, target = model(
        y[:, :128],
        t[:, :128],
        t[:, 128:],
        series_covar=cov,
        labels=y[:, 128:],
        return_asinh=True,
    )
    assert pred.isfinite().all() and (pred.diff(dim=-1) >= 0).all()
    (pred - target).square().mean().backward()
    for p in model.innovation_ridge.parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0

    path = tmp_path / "n18_innov_ridge.ckpt"
    torch.save(pipe.checkpoint_payload(model.state_dict()), path)
    restored = TSICL(path, device="cpu")
    assert restored.forecaster.cfg.ridge_windows == [32, 256, 2048]
    torch.testing.assert_close(
        restored.forecaster(y[:, :128], t[:, :128], t[:, 128:], series_covar=cov), base
    )

    # 3. Regime inversion: short window keeps positive OOS R^2 while long window turns
    # negative and cross-window cosine disagreement spikes near 2.0.
    ridge = model.innovation_ridge
    t_long = torch.arange(-299.0, 25.0).view(1, -1, 1)
    ctx, q = t_long[:, :300], t_long[:, 300:]
    x_sig = torch.randn(1, 324, 1)
    y_stat = 1.5 * x_sig
    y_break = torch.cat((1.5 * x_sig[:, :268], -1.5 * x_sig[:, 268:]), dim=1)

    def inspect_scales(y_series):
        y_pad = torch.cat((y_series[:, :300], torch.full((1, 24, 1), torch.nan)), dim=1)
        arr = torch.stack((y_pad, x_sig), dim=1)
        obs = torch.isfinite(arr[..., 0])
        oh = obs[:, :, :300]
        base_h, base_f = ridge._harmonic_baselines(
            arr[:, :, :300, 0], oh, ctx[..., 0], q[..., 0]
        )
        dh = arr[:, :, :300, 0] - base_h
        df = arr[:, 1:, 300:, 0] - base_f[:, 1:]
        of = obs[:, 1:, 300:]
        eye = torch.eye(1)
        s32 = ridge._scale_summary(
            dh[:, :, -32:], oh[:, :, -32:], df, of, of.any(-1), eye
        )
        s256 = ridge._scale_summary(
            dh[:, :, -256:], oh[:, :, -256:], df, of, of.any(-1), eye
        )
        return s32, s256

    (d32_s, _, _, oos32_s, b32_s), (d256_s, _, _, oos256_s, b256_s) = inspect_scales(
        y_stat
    )
    assert oos32_s.item() > 0.5 and oos256_s.item() > 0.5
    cos_stat = (b32_s * b256_s).sum() / (b32_s.norm() * b256_s.norm())
    assert 1.0 - cos_stat.item() < 0.05

    (d32_b, _, _, oos32_b, b32_b), (d256_b, _, _, oos256_b, b256_b) = inspect_scales(
        y_break
    )
    assert b32_b.item() < 0.0 and b256_b.item() > 0.0
    assert oos32_b.item() > 0.5 and oos256_b.item() < 0.0
    cos_break = (b32_b * b256_b).sum() / (b32_b.norm() * b256_b.norm())
    assert 1.0 - cos_break.item() > 1.9
    assert (d32_b - d256_b).abs().mean().item() > 1.0


def test_usable_only_ridge_is_invariant_to_past_only_duplicate():
    """Proposition 1 (p. 5): adding a past-only copy of a known covariate must not dilute beta."""
    torch.manual_seed(0)
    from tsicl.retrieval import FourierInnovationRidge

    ridge = FourierInnovationRidge(32, windows=(32, 128))
    t = torch.arange(-127.0, 25.0).view(1, -1, 1)
    ctx, q = t[:, :128], t[:, 128:]
    x1 = torch.randn(1, 152, 1)
    x2 = torch.randn(1, 152, 1)
    y = torch.sin(2 * torch.pi * t / 24.0) + 1.2 * x1
    y_pad = torch.cat((y[:, :128], torch.full((1, 24, 1), torch.nan)), dim=1)
    cov_base = torch.stack((y_pad, x1, x2), dim=1)
    obs_base = torch.isfinite(cov_base[..., 0])
    f_base = ridge(cov_base.nan_to_num(0.0), obs_base, ctx, q)

    # Add a past-only exact duplicate of x1 (NaN in future).
    dup = x1.clone()
    dup[:, 128:] = torch.nan
    cov_dup = torch.stack((y_pad, x1, x2, dup), dim=1)
    obs_dup = torch.isfinite(cov_dup[..., 0])
    f_dup = ridge(cov_dup.nan_to_num(0.0), obs_dup, ctx, q)
    assert f_base is not None and f_dup is not None
    assert f_base.isfinite().all() and f_dup.isfinite().all()
    torch.testing.assert_close(f_dup, f_base, atol=1e-6, rtol=1e-5)


def test_per_channel_clock_is_invariant_to_inserted_empty_dates():
    """Proposition 2 (p. 6): inserting an empty timestamp (-1) must not alter valid weights."""
    from tsicl.temporal import GatedCausalGaborBank

    t0 = torch.tensor([[[-12.0], [-11.0], [-10.0], [-9.0], [0.0]]])
    v0 = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0]])
    s0 = torch.ones(1, 5, dtype=torch.bool)
    w0 = GatedCausalGaborBank._per_channel_quadrature_dt(t0, s0)

    # Exact match with uniform trapezoidal weights on complete grids.
    diffs = (t0[:, 1:] - t0[:, :-1]).abs().clamp(min=1e-4)
    ref_w0 = (0.5 * (torch.cat((diffs[:, :1], diffs), dim=1) + torch.cat((diffs, diffs[:, -1:]), dim=1))).clamp(0.1, 10.0)
    torch.testing.assert_close(w0, ref_w0)

    # Insert an unobserved timestamp at t = -1.
    t1 = torch.tensor([[[-12.0], [-11.0], [-10.0], [-9.0], [-1.0], [0.0]]])
    v1 = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    s1 = torch.tensor([[True, True, True, True, False, True]])
    w1 = GatedCausalGaborBank._per_channel_quadrature_dt(t1, s1)

    tau = 24.0 * 4.0
    m0 = ((t0[..., 0] / tau).exp() * w0[..., 0] * v0).sum() / (
        (t0[..., 0] / tau).exp() * w0[..., 0]
    ).sum()
    m1 = ((t1[..., 0] / tau).exp() * w1[..., 0] * v1).sum() / (
        (t1[..., 0] / tau).exp() * w1[..., 0]
    ).sum()
    torch.testing.assert_close(m1, m0, atol=1e-6, rtol=1e-6)

    # End-to-end forward/backward works cleanly with per-channel clock quadrature.
    torch.manual_seed(0)
    model = Perceiver(
        PerceiverConfig(
            d_model=32,
            nhead=4,
            d_ff=64,
            num_latents=12,
            num_latent_layers=1,
        )
    )
    y = torch.randn(2, 48, 1)
    y[0, 10:15] = torch.nan
    cov = torch.randn(2, 2, 56, 1)
    cov[:, 1, ::3] = torch.nan
    t = torch.arange(56.0).view(1, -1, 1).expand(2, -1, -1)
    pred, tgt = model(
        y,
        t[:, :48],
        t[:, 48:],
        series_covar=cov,
        labels=torch.randn(2, 8, 1),
        return_asinh=True,
    )
    assert pred.isfinite().all() and (pred.diff(dim=-1) >= 0).all()
    (pred - tgt).square().mean().backward()
    assert model.head[-1].weight.grad.isfinite().all()


def test_cutoff_context_summary_anchor_gate_and_static_covariates(model):
    """Verify cutoff micro-EMAs, Proposition 2 invariance, anchor_gate/context_proj grads, and static covariates."""
    pipe = TSICL.from_model(model, device="cpu")
    history = torch.randn(2, 48, 1)
    history[0] = history[0].abs()  # nonnegative series
    history[0, ::4] = 0.0  # sparse/intermittent zeros
    labels = torch.randn(2, 8, 1)
    static = torch.tensor([[5.0, -2.0, 1.0], [0.0, 3.0, float("nan")]])

    pred, tgt = pipe.forward_train(history, labels, static_covars=static)
    assert pred.isfinite().all() and (pred.diff(dim=-1) >= 0).all()
    (pred - tgt).square().mean().backward()
    for mod in (model.anchor_gate, model.context_proj, model.static_enc, model.static_proj):
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)

    model.eval()
    with torch.no_grad():
        # Static permutation invariance.
        p_base = pipe.forecast(history, prediction_length=8, static_covars=static, squeeze_output=False)[1]
        p_perm = pipe.forecast(history, prediction_length=8, static_covars=static[:, [2, 0, 1]], squeeze_output=False)[1]
        torch.testing.assert_close(p_base, p_perm, atol=1e-5, rtol=1e-5)

        # All-NaN static covariates match static_covars=None bit-for-bit.
        p_none = pipe.forecast(history, prediction_length=8, squeeze_output=False)[1]
        p_nan = pipe.forecast(
            history, prediction_length=8, static_covars=torch.full_like(static, torch.nan), squeeze_output=False
        )[1]
        torch.testing.assert_close(p_nan, p_none)

        # Constant static covariate levels are preserved (5.0 vs 0.0 -> distinct forecasts).
        p_s5 = pipe.forecast(history[:1], prediction_length=8, static_covars=torch.tensor([[5.0]]), squeeze_output=False)[1]
        p_s0 = pipe.forecast(history[:1], prediction_length=8, static_covars=torch.tensor([[0.0]]), squeeze_output=False)[1]
        assert not torch.allclose(p_s5, p_s0)

        # Dict static_covariates matches tensor static_covars.
        d_samples = [
            {"target": history[0], "static_covariates": {"a": 5.0, "b": -2.0, "c": 1.0}},
            {"target": history[1], "static_covariates": {"b": 3.0, "a": 0.0}},
        ]
        p_dict = pipe.forecast(d_samples, prediction_length=8, squeeze_output=False)[1]
        torch.testing.assert_close(p_dict, p_base, atol=1e-5, rtol=1e-5)

        # Cutoff micro-EMAs in _context_summary are invariant to inserting an empty timestamp.
        from tsicl.normalization import LinearDetrender

        t0 = torch.tensor([[[-12.0], [-11.0], [-10.0], [-9.0], [0.0]]])
        y0 = torch.tensor([[[1.0], [2.0], [1.5], [3.0], [5.0]]])
        t1 = torch.tensor([[[-12.0], [-11.0], [-10.0], [-9.0], [-1.0], [0.0]]])
        y1 = torch.tensor([[[1.0], [2.0], [1.5], [3.0], [float("nan")], [5.0]]])
        n0, _, d0, s0, _ = model._normalize(y0, t0, None)
        n1, _, d1, s1, _ = model._normalize(y1, t1, None)
        x0, o0 = model._align(n0, None, 1)
        x1, o1 = model._align(n1, None, 1)
        _, _, li0 = model._embed(x0, o0, 5)
        _, _, li1 = model._embed(x1, o1, 6)
        c0 = model._context_summary(y0, x0, o0, t0, li0, d0, s0)
        c1 = model._context_summary(y1, x1, o1, t1, li1, d1, s1)
        # First 6 features are cutoff stats + micro-EMAs (strictly invariant to empty timestamp).
        torch.testing.assert_close(c0[:, :6], c1[:, :6], atol=1e-6, rtol=1e-6)
        assert isinstance(d0, LinearDetrender)


def test_pipeline_mean_estimator_multipath_rollout_cross_variate_and_safe_squeeze(model):
    """Verify 99-quantile trapezoidal mean, multi-path rollout, cross-variate mode, and safe squeezing."""
    model.cfg.max_target_length = 4
    model.eval()
    pipe = TSICL.from_model(model, device="cpu")

    # 1. Safe squeeze_output preserves horizon and quantile dims at H=1 and Q=1.
    hist1 = torch.randn(32)
    pt_h1, q_h1 = pipe.forecast(hist1, prediction_length=1, quantile_levels=[0.5])
    assert pt_h1.shape == (1,) and q_h1.shape == (1, 1)

    # 2. point_estimator="mean" integrates all 99 quantiles with trapezoidal weights summing to 1.
    torch.testing.assert_close(pipe._mean_weights.sum(), torch.tensor(1.0))
    pt_mean, _ = pipe.forecast(hist1, prediction_length=4, point_estimator="mean", squeeze_output=False)
    all_levels = [round(float(q), 8) for q in pipe._quantile_grid.tolist()]
    _, q_all = pipe.forecast(hist1, prediction_length=4, quantile_levels=all_levels, squeeze_output=False)
    expected_mean = (q_all * pipe._mean_weights).sum(dim=-1, keepdim=True)
    torch.testing.assert_close(pt_mean, expected_mean, atol=1e-5, rtol=1e-5)

    # 3. Multi-path rollout (H=10 > max_target_length=4) is deterministic, monotone, and supports static_covars.
    hist_b = torch.randn(2, 32, 1)
    stat_b = torch.tensor([[1.0, 2.0], [3.0, -1.0]])
    _, q_roll_a = pipe.forecast(hist_b, prediction_length=10, static_covars=stat_b, rollout_paths=5, squeeze_output=False)
    _, q_roll_b = pipe.forecast(hist_b, prediction_length=10, static_covars=stat_b, rollout_paths=5, squeeze_output=False)
    torch.testing.assert_close(q_roll_a, q_roll_b)
    assert q_roll_a.isfinite().all() and (q_roll_a.diff(dim=-1) >= -1e-6).all()
    # Multi-path rollout differs on block 2+ from single median path (rollout_paths=1), identical on block 1.
    _, q_roll_1 = pipe.forecast(hist_b, prediction_length=10, static_covars=stat_b, rollout_paths=1, squeeze_output=False)
    torch.testing.assert_close(q_roll_a[:, :, :4], q_roll_1[:, :, :4])
    assert not torch.allclose(q_roll_a[:, :, 4:], q_roll_1[:, :, 4:])

    # 4. cross_variate=True lets variate 0 attend to variate 1's history while cross_variate=False stays independent.
    mv = torch.randn(1, 32, 2)
    mv_alt = mv.clone()
    mv_alt[0, -4:, 1] += 10.0  # alter profile (a constant offset is removed by Standardizer)
    _, q_ind_0 = pipe.forecast(mv, prediction_length=4, cross_variate=False, squeeze_output=False)
    _, q_ind_1 = pipe.forecast(mv_alt, prediction_length=4, cross_variate=False, squeeze_output=False)
    torch.testing.assert_close(q_ind_0[:, 0], q_ind_1[:, 0])

    _, q_cv_0 = pipe.forecast(mv, prediction_length=4, cross_variate=True, squeeze_output=False)
    _, q_cv_1 = pipe.forecast(mv_alt, prediction_length=4, cross_variate=True, squeeze_output=False)
    assert not torch.allclose(q_cv_0[:, 0], q_cv_1[:, 0])

    # cross_variate=True also composes cleanly with known future covariates.
    fut_cov = torch.randn(1, 36, 1)
    _, q_cv_cov = pipe.forecast(mv, covars=fut_cov, prediction_length=4, cross_variate=True, squeeze_output=False)
    assert q_cv_cov.shape == (1, 2, 4, 9) and q_cv_cov.isfinite().all()


def test_channelwise_detrend_is_independent_of_target_and_future():
    t = torch.arange(16.0).view(1, 16, 1)
    q = torch.tensor([16.0, 19.0]).view(1, 2, 1)
    ramp = torch.cat((t, q), dim=1)[:, None]
    alt = (-1.0) ** t
    _, legacy, *_ = Perceiver._normalize(alt, t, ramp, q)
    assert legacy.abs().max() > 1.6
    y, x, _, _, features = Perceiver._normalize(t, t, ramp, q, channelwise=True)
    _, other, _, _, other_features = Perceiver._normalize(alt, t, ramp, q, channelwise=True)
    torch.testing.assert_close(x, torch.zeros_like(x))
    torch.testing.assert_close(x, other)
    torch.testing.assert_close(y, x[:, 0, :16])
    torch.testing.assert_close(features[:, 0], features[:, 1])
    torch.testing.assert_close(features[:, 1], other_features[:, 1])
    torch.testing.assert_close(features[0, 1], torch.tensor([1., 7.5, 0.]).asinh())

    ramp[:, :, 16:] += 100
    _, changed, _, _, changed_features = Perceiver._normalize(alt, t, ramp, q, channelwise=True)
    torch.testing.assert_close(changed_features, other_features)
    torch.testing.assert_close(changed[:, :, :16], other[:, :, :16])
    torch.testing.assert_close(changed[:, :, 16:], other[:, :, 16:] + 100)


def test_channelwise_projection_gradient_and_checkpoint(model, tmp_path):
    from dataclasses import replace

    net = Perceiver(replace(model.cfg, channelwise_detrend=True))
    assert net.count_parameters() - model.count_parameters() == 3 * model.cfg.d_model
    t = torch.arange(20.).view(1, 20, 1)
    cov = torch.cat((t, t.sin()), dim=0)[None]
    cov[:, 0, 3] = torch.nan
    cov[:, 1, :16] = torch.nan
    args = (t[:, :16].cos(), t[:, :16], t[:, 16:])
    pred = net(*args, series_covar=cov)
    pred.mean().backward()
    grad = net.trend_proj.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    with torch.no_grad():
        net.trend_proj.weight.normal_(std=0.1)
    path = tmp_path / "channelwise.ckpt"
    torch.save(TSICL.from_model(net, device="cpu").checkpoint_payload(net.state_dict()), path)
    restored = TSICL(path, device="cpu").forecaster
    torch.testing.assert_close(restored(*args, series_covar=cov), net(*args, series_covar=cov))
