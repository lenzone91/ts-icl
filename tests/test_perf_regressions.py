import numpy as np
import pytest
import torch

from tsicl import TSICL
from tsicl.utils.scaler import CustomStandardScaler


@pytest.fixture
def model():
    torch.manual_seed(42)
    return TSICL(model_path="tests/tsicl-dummy.ckpt", allow_auto_download=False)


def test_ragged_forecast_checks_covariate_length_before_truncating(model):
    targets = [torch.randn(12), torch.randn(16)]
    covars = [torch.randn(8), torch.randn(20)]

    with pytest.raises(ValueError, match="Covariate of seq len 8 does not match context len 12"):
        model.forecast(targets, covars=covars, prediction_length=4, context_length=4, device="cpu")


@pytest.mark.parametrize("covars_on_horizon", [True, False])
def test_ragged_recursive_covariate_inference_keeps_sample_independent(model, covars_on_horizon):
    horizon = 4
    targets = [torch.randn(12), torch.randn(16), torch.randn(12)]
    extra = horizon if covars_on_horizon else 0
    covars = [torch.randn(len(target) + extra) for target in targets]
    covars[0][::2] = torch.nan
    covars[2][1] = torch.nan
    options = dict(
        prediction_length=horizon,
        allow_auto_complete=covars_on_horizon,
        allow_covar_forecast=not covars_on_horizon,
        squeeze_output=False,
        device="cpu",
    )

    _, batched = model.forecast(targets, covars=covars, **options)
    _, single = model.forecast(targets[0], covars=covars[0], **options)
    torch.testing.assert_close(batched[0], single[0])


def test_ragged_missing_targets_keep_all_variates_in_one_batch(model):
    target = torch.randn(12, 2)
    target[::3, 0] = torch.nan
    other = torch.randn(16, 2)
    options = dict(prediction_length=4, squeeze_output=False, device="cpu")

    _, predictions = model.forecast([target, other], batch_size=1, **options)
    _, expected = model.forecast(target.unsqueeze(0), batch_size=2, **options)
    torch.testing.assert_close(predictions[0], expected[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ragged_targets_can_live_on_different_devices(model):
    targets = [torch.randn(12), torch.randn(16), torch.randn(12).cuda()]
    options = dict(prediction_length=4, squeeze_output=False, device="cpu")

    _, mixed = model.forecast(targets, **options)
    _, cpu = model.forecast([x.cpu() for x in targets], **options)
    torch.testing.assert_close(mixed, cpu, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("denormalize", [True, False])
def test_impute_replace_by_gt_preserves_only_original_observations(model, denormalize):
    targets = torch.randn(2, 16)
    targets[0, ::3] = torch.nan
    targets[1, 2] = torch.nan
    observed = ~targets.isnan()
    options = dict(denormalize=denormalize, squeeze_output=False, device="cpu")

    _, original = model.impute(targets, replace_by_gt=False, **options)
    _, replaced = model.impute(targets, replace_by_gt=True, **options)
    truth = targets.unsqueeze(-1)
    if not denormalize:
        assert isinstance(model.scaler, CustomStandardScaler)
        truth = model.scaler.transform(truth)

    original, replaced = original[:, 0], replaced[:, 0]
    torch.testing.assert_close(replaced[~observed], original[~observed])
    torch.testing.assert_close(replaced[observed], truth.expand_as(replaced)[observed])


def test_compiled_forecaster_has_the_same_state_dict_keys(model):
    compiled = TSICL(model_path="tests/tsicl-dummy.ckpt", allow_auto_download=False, compile=True)
    compiled.forecaster.load_state_dict(model.forecaster.state_dict(), strict=True)
    model.forecaster.load_state_dict(compiled.forecaster.state_dict(), strict=True)


@pytest.mark.parametrize("covariates_on_horizon", [True, False])
def test_network_accepts_precomputed_covariate_availability(model, covariates_on_horizon):
    context, horizon = 12, 4
    y = torch.randn(2, context, 1)
    coords = torch.linspace(0, 1, context + horizon).view(1, -1, 1).expand(2, -1, -1)
    n_cov = context + horizon if covariates_on_horizon else context
    z = torch.randn(2, 2, n_cov, 1)
    args = (y, coords[:, :context], coords)
    covar_coords = coords[:, :n_cov]
    net = model.forecaster

    with torch.no_grad():
        automatic = net(*args, z, covar_coords)
        complete = net(*args, z, covar_coords, covariates_complete=True)
        torch.testing.assert_close(automatic, complete)

        observed = torch.ones_like(z[..., 0], dtype=torch.bool)
        observed[0, 0, ::2] = False
        observed[1, 1, :] = False
        with_nan = net(*args, z.masked_fill(~observed.unsqueeze(-1), torch.nan), covar_coords)
        with_mask = net(*args, z, covar_coords, covariate_observed=observed)
        torch.testing.assert_close(with_nan, with_mask)


def test_univariate_training_keeps_channel_mixer_gradients(model):
    net = model.forecaster.train()
    y = torch.randn(2, 12, 1)
    coords = torch.linspace(0, 1, 16).view(1, -1, 1).expand(2, -1, -1)
    net(y, coords[:, :12], coords, undo_asinh_transform=False).mean().backward()

    mixer_attention = net.encoder.cross_attend_channels[0][0]
    for param in mixer_attention.parameters():
        assert param.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_training_preserves_small_cross_attention_gradients(model):
    net = model.forecaster.cuda().train()
    context, horizon = 64, 16
    y = torch.randn(2, context, 1, device="cuda")
    z = torch.randn(2, 3, context + horizon, 1, device="cuda")
    coords = torch.linspace(0, 1, context + horizon, device="cuda").view(1, -1, 1).expand(2, -1, -1)
    param = net.tf_icl.cross_attn[0].fn.to_out.weight

    def gradient(scale):
        pred = net(y, coords[:, :context], coords, z, coords, undo_asinh_transform=False)
        return torch.autograd.grad(pred.mean() * scale, param)[0] / scale

    # A power of two leaves the gradient unchanged after unscaling in FP32/BF16.
    torch.testing.assert_close(gradient(2**-20), gradient(1), atol=1e-6, rtol=1e-3)


@pytest.mark.parametrize("masked", [False, True])
def test_irregular_rank2_value_cross_attention_matches_dense_fwd_and_bwd(model, masked):
    enc = model.forecaster.encoder.train()
    cross_attn = enc.cross_attend_blocks[0]
    n, t = 4, 32
    x = torch.randn(n, enc.num_latents, enc.latents.shape[-1], requires_grad=True)
    coords = torch.rand(n, t, 1).sort(dim=1).values
    k = enc.pos_encoding(coords).detach()
    y = torch.randn(n, t, 1)
    mask = None
    if masked:
        mask = torch.rand(n, t) > 0.25
        mask[0] = False  # all-masked row guard

    params = [x, *enc.lift_values.parameters(), *cross_attn.parameters()]

    out_dense = cross_attn(x, k=k, v=enc.lift_values(y), mask=mask) + x
    grads_dense = torch.autograd.grad(out_dense.square().mean(), params)

    out_rank2 = enc._val_xattn_rank2_irregular(x, k, y, mask)
    grads_rank2 = torch.autograd.grad(out_rank2.square().mean(), params)

    torch.testing.assert_close(out_rank2, out_dense, atol=1e-5, rtol=1e-5)
    for g_r2, g_ref in zip(grads_rank2, grads_dense):
        torch.testing.assert_close(g_r2, g_ref, atol=1e-5, rtol=1e-4)


def test_point_estimator_supports_numpy_quantile_levels_and_median_fallback(model):
    q_levels = np.linspace(0.1, 0.9, 9)
    q_indices = model._get_quantile_indices(q_levels)
    estimator = model._get_point_estimator("median", q_indices, q_levels)
    sample = torch.arange(9, dtype=torch.float32).view(1, 1, 9)
    assert estimator(sample).item() == pytest.approx(4.0)

    q_no_median = [0.1, 0.9]
    q_indices_no_median = model._get_quantile_indices(q_no_median)
    with pytest.warns(UserWarning, match="switch to `mean` estimator"):
        fallback = model._get_point_estimator("median", q_indices_no_median, q_no_median)
    assert fallback(torch.tensor([[[2.0, 8.0]]])).item() == pytest.approx(5.0)

    with pytest.raises(ValueError, match="Point estimator should be"):
        model._get_point_estimator("mode", q_indices, q_levels)
