import numpy as np
import pytest
import torch

from tsicl import TSICL
from tsicl.utils.scaler import CustomStandardScaler


@pytest.fixture
def model():
    torch.manual_seed(42)
    return TSICL(model_path="tests/tsicl-dummy.ckpt", allow_auto_download=False, device="cpu")


def test_ragged_forecast_checks_covariate_length_before_truncating(model):
    targets = [torch.randn(12), torch.randn(16)]
    covars = [torch.randn(8), torch.randn(20)]

    with pytest.raises(ValueError, match="Covariate of seq len 8 does not match context len 12"):
        model.forecast(targets, covars=covars, prediction_length=4, context_length=4)


@pytest.mark.parametrize("covars_on_horizon", [True, False])
def test_ragged_sparse_covariate_inference_keeps_sample_independent(model, covars_on_horizon):
    horizon = 4
    targets = [torch.randn(12), torch.randn(16), torch.randn(12)]
    extra = horizon if covars_on_horizon else 0
    covars = [torch.randn(len(target) + extra) for target in targets]
    covars[0][::2] = torch.nan
    covars[2][1] = torch.nan
    options = dict(
        prediction_length=horizon,
        squeeze_output=False,
    )

    _, batched = model.forecast(targets, covars=covars, **options)
    _, single = model.forecast(targets[0], covars=covars[0], **options)
    torch.testing.assert_close(batched[0], single[0])


def test_ragged_missing_targets_keep_all_variates_in_one_batch(model):
    target = torch.randn(12, 2)
    target[::3, 0] = torch.nan
    other = torch.randn(16, 2)
    options = dict(prediction_length=4, squeeze_output=False)

    _, predictions = model.forecast([target, other], batch_size=1, **options)
    _, expected = model.forecast(target.unsqueeze(0), batch_size=2, **options)
    torch.testing.assert_close(predictions[0], expected[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ragged_targets_can_live_on_different_devices(model):
    targets = [torch.randn(12), torch.randn(16), torch.randn(12).cuda()]
    options = dict(prediction_length=4, squeeze_output=False)

    _, mixed = model.forecast(targets, **options)
    _, cpu = model.forecast([x.cpu() for x in targets], **options)
    torch.testing.assert_close(mixed, cpu, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("denormalize", [True, False])
def test_impute_replace_by_gt_preserves_only_original_observations(model, denormalize):
    targets = torch.randn(2, 16)
    targets[0, ::3] = torch.nan
    targets[1, 2] = torch.nan
    observed = ~targets.isnan()
    options = dict(denormalize=denormalize, squeeze_output=False)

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
    grid_len = context + horizon
    y = torch.randn(2, context, 1)
    coords = torch.linspace(0, 1, grid_len).view(1, -1, 1).expand(2, -1, -1)
    n_cov = context + horizon if covariates_on_horizon else context
    z = torch.randn(2, 2, n_cov, 1)
    args = (y, coords[:, :context], coords)
    covar_coords = coords[:, :n_cov]
    net = model.forecaster

    with torch.no_grad():
        automatic = net(*args, z, covar_coords, grid_len=grid_len)
        complete = net(*args, z, covar_coords, grid_len=grid_len, covariates_complete=True)
        torch.testing.assert_close(automatic, complete)

        observed = torch.ones_like(z[..., 0], dtype=torch.bool)
        observed[0, 0, ::2] = False
        observed[1, 1, :] = False
        with_nan = net(*args, z.masked_fill(~observed.unsqueeze(-1), torch.nan), covar_coords, grid_len=grid_len)
        with_mask = net(*args, z, covar_coords, grid_len=grid_len, covariate_observed=observed)
        torch.testing.assert_close(with_nan, with_mask)


def test_training_keeps_v2_encoder_and_var_attn_gradients(model):
    net = model.forecaster.train()
    try:
        y = torch.randn(2, 12, 1)
        z = torch.randn(2, 2, 16, 1)
        coords = torch.linspace(0, 1, 16).view(1, -1, 1).expand(2, -1, -1)
        net(y, coords[:, :12], coords, z, coords, undo_asinh_transform=False, grid_len=16).mean().backward()

        assert net.encoder.freq_tokens.grad is not None
        assert net.tf_icl.role_emb.grad is not None
        for param in net.tf_icl.var_attn[0].parameters():
            assert param.grad is not None
    finally:
        net.zero_grad(set_to_none=True)
        net.eval()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_training_preserves_small_cross_attention_gradients(model):
    net = model.forecaster.cuda().train()
    context, horizon = 64, 16
    y = torch.randn(2, context, 1, device="cuda")
    z = torch.randn(2, 3, context + horizon, 1, device="cuda")
    coords = torch.linspace(0, 1, context + horizon, device="cuda").view(1, -1, 1).expand(2, -1, -1)
    param = net.tf_icl.cross_attn[0].fn.to_out.weight

    def gradient(scale):
        pred = net(y, coords[:, :context], coords, z, coords, undo_asinh_transform=False, grid_len=context + horizon)
        return torch.autograd.grad(pred.mean() * scale, param)[0] / scale

    # A power of two leaves the gradient unchanged after unscaling in FP32/BF16.
    torch.testing.assert_close(gradient(2**-20), gradient(1), atol=1e-6, rtol=1e-3)


@pytest.mark.parametrize("masked", [False, True])
def test_irregular_rank2_value_cross_attention_matches_dense_fwd_and_bwd(model, masked):
    from tsicl.model.encoder.blocks.rank2_xattn import val_xattn_rank2_irregular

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

    out_rank2 = val_xattn_rank2_irregular(enc.lift_values, cross_attn, x, k, y, mask, enc.training)
    grads_rank2 = torch.autograd.grad(out_rank2.square().mean(), params)

    torch.testing.assert_close(out_rank2, out_dense, atol=1e-5, rtol=1e-5)
    for g_r2, g_ref in zip(grads_rank2, grads_dense):
        torch.testing.assert_close(g_r2, g_ref, atol=1e-5, rtol=1e-4)


def test_point_estimator_is_decoupled_from_requested_quantiles(model):
    q_levels = np.linspace(0.1, 0.9, 9)
    q_indices = model._get_quantile_indices(q_levels)
    assert len(q_indices) == 9

    full_q = torch.arange(1, 100, dtype=torch.float32).view(1, 1, 99)
    med_est = model._get_point_estimator("median")
    mean_est = model._get_point_estimator("mean")
    assert med_est(full_q).item() == pytest.approx(50.0)
    assert mean_est(full_q).item() == pytest.approx(50.0)

    # End-to-end: requesting non-symmetric quantiles [0.8, 0.9] must not bias the point forecast.
    torch.manual_seed(5)
    y = torch.randn(2, 16)
    pt_default, _ = model.forecast(y, prediction_length=4, quantile_levels=q_levels, squeeze_output=False)
    pt_tail, q_tail = model.forecast(y, prediction_length=4, quantile_levels=[0.8, 0.9], squeeze_output=False)
    assert q_tail.shape[-1] == 2
    torch.testing.assert_close(pt_tail, pt_default)

    with pytest.raises(ValueError, match="Point estimator should be"):
        model._get_point_estimator("mode")


def test_context_mask_matches_physical_deletion(model):
    net = model.forecaster
    torch.manual_seed(0)
    t_ctx, t_tgt = 16, 4
    grid_len = t_ctx + t_tgt
    coords = torch.linspace(0.0, 1.0, grid_len).view(1, -1, 1)
    coords_c, coords_t = coords[:, :t_ctx], coords[:, t_ctx:]
    series = torch.randn(1, t_ctx, 1)
    mask = torch.ones(1, t_ctx, dtype=torch.bool)
    mask[0, [1, 4, 5, 11, 14]] = False
    series_with_nans = series.masked_fill(~mask.unsqueeze(-1), torch.nan)

    with torch.no_grad():
        out_masked = net(
            series=series_with_nans,
            coords=coords_c,
            target_coords=torch.cat([coords_c, coords_t], dim=1),
            mask=mask,
            undo_asinh_transform=True,
            grid_len=grid_len,
        )
        obs = mask[0]
        out_compact = net(
            series=series[:, obs],
            coords=coords_c[:, obs],
            target_coords=torch.cat([coords_c[:, obs], coords_t], dim=1),
            mask=None,
            undo_asinh_transform=True,
            grid_len=grid_len,
        )

    torch.testing.assert_close(out_masked, out_compact, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("use_covar", [False, True])
def test_missing_values_are_batch_invariant(model, use_covar):
    torch.manual_seed(7)
    t_ctx, horizon = 20, 4
    targets = torch.randn(4, t_ctx)
    targets[1, [2, 7, 13, 18]] = torch.nan
    targets[2, ::2] = torch.nan
    targets[3, :15] = torch.nan  # 75% missing vs 0% missing in sample 0

    covars_f = torch.randn(4, t_ctx + horizon, 2) if use_covar else None
    covars_i = torch.randn(4, t_ctx, 2) if use_covar else None
    if covars_f is not None and covars_i is not None:
        covars_f[2, [1, 5], 0] = torch.nan
        covars_i[2, [1, 5], 0] = torch.nan

    _, q_f_batched = model.forecast(targets, covars=covars_f, prediction_length=horizon, batch_size=4, squeeze_output=False)
    _, q_f_single = model.forecast(targets, covars=covars_f, prediction_length=horizon, batch_size=1, squeeze_output=False)
    torch.testing.assert_close(q_f_batched, q_f_single, atol=1e-5, rtol=1e-4)

    _, q_i_batched = model.impute(targets, covars=covars_i, batch_size=4, squeeze_output=False)
    _, q_i_single = model.impute(targets, covars=covars_i, batch_size=1, squeeze_output=False)
    torch.testing.assert_close(q_i_batched, q_i_single, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("use_covar", [False, True])
def test_masked_training_backward_zero_grad_on_masked_positions(model, use_covar):
    net = model.forecaster
    net.train()
    try:
        torch.manual_seed(11)
        bs, t_ctx, t_tgt = 2, 16, 4
        coords = torch.linspace(0.0, 1.0, t_ctx + t_tgt).view(1, -1, 1).expand(bs, -1, -1)
        coords_c = coords[:, :t_ctx]
        series = torch.randn(bs, t_ctx, 1, requires_grad=True)
        mask = torch.ones(bs, t_ctx, dtype=torch.bool)
        mask[0, [0, 3, 9]] = False
        mask[1, [2, 5, 6, 12, 15]] = False

        covar = torch.randn(bs, 2, t_ctx + t_tgt, 1) if use_covar else None
        if covar is not None:
            covar[0, 1, [4, 10], 0] = torch.nan

        out = net(
            series=series,
            coords=coords_c,
            target_coords=coords,
            series_covar=covar,
            coords_covar=coords if use_covar else None,
            mask=mask,
            undo_asinh_transform=False,
            grid_len=t_ctx + t_tgt,
        )
        out.mean().backward()

        assert series.grad is not None
        assert torch.isfinite(series.grad).all()
        assert (series.grad[~mask] == 0).all()
        assert (series.grad[mask].abs() > 0).any()
        for p in net.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
    finally:
        net.zero_grad(set_to_none=True)
        net.eval()


def test_past_only_and_mixed_covariates_are_used_directly(model):
    torch.manual_seed(13)
    t_ctx, horizon = 16, 4
    y = torch.randn(2, t_ctx)
    c_past = torch.randn(2, t_ctx, 2)
    c_past[0, :, 1] = torch.nan  # all-NaN covariate channel should not crash

    _, q_univar = model.forecast(y, prediction_length=horizon, squeeze_output=False)
    _, q_past = model.forecast(y, covars=c_past, prediction_length=horizon, squeeze_output=False)
    assert torch.isfinite(q_past).all()
    assert not torch.allclose(q_past, q_univar)

    # Mixed dict: covar_1 is past-only (padded with NaN on future), covar_2 is known-future
    mixed_dicts = [
        {
            "target": y[i],
            "past_covariates": {"covar_1": c_past[i, :, 0], "covar_2": torch.randn(t_ctx)},
            "future_covariates": {"covar_2": torch.randn(horizon)},
        }
        for i in range(2)
    ]
    _, q_mixed = model.forecast(mixed_dicts, prediction_length=horizon, squeeze_output=False)
    assert torch.isfinite(q_mixed).all()


@pytest.mark.parametrize("covar_mode", ["none", "past_only", "known_future", "mixed"])
@pytest.mark.parametrize("denormalize", [True, False])
def test_long_rollout_handles_all_covariate_modes(model, covar_mode, denormalize):
    torch.manual_seed(19)
    orig_max_tgt = model.max_target_length
    model.max_target_length = 4
    try:
        t_ctx, horizon = 12, 10  # 3 rollout chunks: 4 + 4 + 2
        y = torch.randn(2, t_ctx)
        y[1, [2, 6]] = torch.nan

        if covar_mode == "none":
            covars = None
        elif covar_mode == "past_only":
            covars = torch.randn(2, t_ctx, 2)
            covars[0, [1, 5], 0] = torch.nan
        elif covar_mode == "known_future":
            covars = torch.randn(2, t_ctx + horizon, 2)
            covars[0, [1, 14], 0] = torch.nan
        else:
            covars = torch.randn(2, t_ctx + horizon, 2)
            covars[:, t_ctx:, 0] = torch.nan  # channel 0 past-only, channel 1 known-future

        mean, quantiles = model.forecast(
            y,
            covars=covars,
            prediction_length=horizon,
            denormalize=denormalize,
            squeeze_output=False,
        )
        assert mean.shape == (2, 1, horizon, 1)
        assert quantiles.shape == (2, 1, horizon, 9)
        assert torch.isfinite(mean).all() and torch.isfinite(quantiles).all()
    finally:
        model.max_target_length = orig_max_tgt


@pytest.mark.parametrize("covar_mode", ["none", "past_only", "known_future", "mixed"])
@pytest.mark.parametrize("denormalize", [True, False])
@pytest.mark.parametrize("replace_by_gt", [True, False])
def test_impute_and_forecast_is_independent_and_concatenated(model, covar_mode, denormalize, replace_by_gt):
    torch.manual_seed(29)
    t_ctx, horizon = 16, 4
    y = torch.randn(2, t_ctx)
    y[0, [1, 7, 13]] = torch.nan
    y[1, [3, 10]] = torch.nan

    if covar_mode == "none":
        covars = None
        covars_past = None
    elif covar_mode == "past_only":
        covars = torch.randn(2, t_ctx, 2)
        covars[0, [2, 8], 0] = torch.nan
        covars_past = covars
    elif covar_mode == "known_future":
        covars = torch.randn(2, t_ctx + horizon, 2)
        covars[0, [2, 17], 0] = torch.nan
        covars_past = covars[:, :t_ctx]
    else:
        covars = torch.randn(2, t_ctx + horizon, 2)
        covars[:, t_ctx:, 0] = torch.nan
        covars[1, [4, 11], 1] = torch.nan
        covars_past = covars[:, :t_ctx]

    pt_both, q_both = model.impute_and_forecast(
        y,
        covars=covars,
        prediction_length=horizon,
        denormalize=denormalize,
        replace_by_gt=replace_by_gt,
        squeeze_output=False,
    )
    pt_imp, q_imp = model.impute(
        y,
        covars=covars_past,
        denormalize=denormalize,
        replace_by_gt=replace_by_gt,
        squeeze_output=False,
    )
    pt_fc, q_fc = model.forecast(
        y,
        covars=covars,
        prediction_length=horizon,
        denormalize=denormalize,
        squeeze_output=False,
    )

    assert pt_both.shape == (2, 1, t_ctx + horizon, 1)
    assert q_both.shape == (2, 1, t_ctx + horizon, 9)
    assert torch.isfinite(pt_both).all() and torch.isfinite(q_both).all()
    torch.testing.assert_close(pt_both, torch.cat([pt_imp, pt_fc], dim=-2))
    torch.testing.assert_close(q_both, torch.cat([q_imp, q_fc], dim=-2))


def test_impute_and_forecast_supports_mixed_dicts_long_rollout_and_enforces_context_limit(model):
    torch.manual_seed(31)
    t_ctx, horizon = 12, 10
    y = torch.randn(2, t_ctx)
    y[0, [2, 9]] = torch.nan
    mixed_dicts = [
        {
            "target": y[i],
            "past_covariates": {"c_past": torch.randn(t_ctx), "c_known": torch.randn(t_ctx)},
            "future_covariates": {"c_known": torch.randn(horizon)},
        }
        for i in range(2)
    ]

    orig_max_tgt = model.max_target_length
    orig_max_ctx = model.max_context_length
    model.max_target_length = 4
    try:
        pt, q = model.impute_and_forecast(
            mixed_dicts,
            prediction_length=horizon,
            denormalize=True,
            squeeze_output=False,
        )
        assert isinstance(pt, torch.Tensor) and isinstance(q, torch.Tensor)
        assert pt.shape == (2, 1, t_ctx + horizon, 1)
        assert q.shape == (2, 1, t_ctx + horizon, 9)
        assert torch.isfinite(pt).all() and torch.isfinite(q).all()
        for i in range(2):
            obs = ~y[i].isnan()
            torch.testing.assert_close(pt[i, 0, :t_ctx, 0][obs], y[i][obs])

        # Long context (T > max_context_length) now works via sliding-window imputation rollout
        model.max_context_length = 8
        pt_long, q_long = model.impute_and_forecast(
            torch.randn(1, 10), prediction_length=2, squeeze_output=False
        )
        assert pt_long.shape == (1, 1, 12, 1) and q_long.shape == (1, 1, 12, 9)
        pt_rag, q_rag = model.impute_and_forecast(
            [torch.randn(6), torch.randn(10)], prediction_length=2, squeeze_output=False
        )
        assert isinstance(pt_rag, list) and [x.shape for x in pt_rag] == [(1, 8, 1), (1, 12, 1)]
        assert isinstance(q_rag, list) and [x.shape for x in q_rag] == [(1, 8, 9), (1, 12, 9)]

        with pytest.raises(ValueError):
            model.impute_and_forecast(torch.randn(1, 6), prediction_length=0)
    finally:
        model.max_target_length = orig_max_tgt
        model.max_context_length = orig_max_ctx


def test_icl_rank2_unified_embed_matches_dense_cross_attention_fwd_and_bwd(model):
    from tsicl.model.icl_learning.rank2_embed import (
        prepare_rank2_unified_weights,
        rank2_fuse_scalars,
        rank2_unknown_target,
    )

    torch.manual_seed(37)
    icl = model.forecaster.tf_icl.train()
    try:
        cross_attn, cross_ff = icl.cross_attn[0], icl.cross_attn[1]
        m_obs_len = 24
        v_obs = torch.randn(m_obs_len, requires_grad=True)

        # Dense reference for observed scalars `_fuse_values(v)` and unknown target `_unknown_target()`:
        q_obs = icl.target_token.unsqueeze(0).expand(m_obs_len, -1, -1)
        sep_obs = icl.sep_token.unsqueeze(0).expand(m_obs_len, -1, -1)
        y_tok = icl.y_encoder(v_obs.unsqueeze(-1)).unsqueeze(1)
        kv_obs = torch.cat([y_tok, sep_obs], dim=1)
        x_obs_dense = cross_attn(q_obs, k=kv_obs, v=kv_obs) + q_obs
        out_obs_dense = (x_obs_dense + cross_ff(x_obs_dense))[:, 0]

        q_unk = icl.target_token.unsqueeze(0)
        kv_unk = icl.sep_token.unsqueeze(0)
        x_unk_dense = cross_attn(q_unk, k=kv_unk, v=kv_unk) + q_unk
        out_unk_dense = (x_unk_dense + cross_ff(x_unk_dense))[0, 0]

        params = [
            v_obs,
            icl.target_token,
            icl.sep_token,
            *icl.y_encoder.parameters(),
            *cross_attn.parameters(),
            *cross_ff.parameters(),
        ]
        grads_dense = torch.autograd.grad((out_obs_dense.square().mean() + out_unk_dense.square().mean()), params)

        # Exact rank-2 unified contraction:
        y_quad, y_ck, s_sep, m_obs, m_sep, base_bias = prepare_rank2_unified_weights(
            cross_attn, icl.target_token, icl.sep_token, icl.y_encoder, v_obs.dtype
        )
        out_obs_r2 = rank2_fuse_scalars(cross_ff, v_obs, y_quad, y_ck, s_sep, m_obs, base_bias, cross_attn.norm_k.eps)
        out_unk_r2 = rank2_unknown_target(cross_ff, s_sep, m_sep, base_bias)
        grads_r2 = torch.autograd.grad((out_obs_r2.square().mean() + out_unk_r2.square().mean()), params)

        torch.testing.assert_close(out_obs_r2, out_obs_dense, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_unk_r2, out_unk_dense, atol=1e-5, rtol=1e-5)
        for g_r2, g_ref in zip(grads_r2, grads_dense):
            torch.testing.assert_close(g_r2, g_ref, atol=1e-5, rtol=1e-4)
    finally:
        icl.eval()


def test_tta_sort_quantiles_enforces_monotonicity(model):
    torch.manual_seed(41)
    y = torch.randn(3, 16)
    y[0, [2, 9]] = torch.nan
    cov = torch.randn(3, 20, 2)

    # Forecast defaults to tta="lite" (sorted); impute supports explicit tta="lite".
    _, q_f = model.forecast(y, covars=cov, prediction_length=4, squeeze_output=False)
    _, q_i_lite = model.impute(y, covars=cov[:, :16], tta="lite", squeeze_output=False)
    _, q_if = model.impute_and_forecast(y, covars=cov, prediction_length=4, tta="lite", squeeze_output=False)
    for q in (q_f, q_i_lite, q_if):
        assert (q[..., 1:] >= q[..., :-1]).all()

    # Raw tta="none" preserves unsorted head outputs from an untrained random network.
    _, q_f_raw = model.forecast(y, covars=cov, prediction_length=4, tta="none", squeeze_output=False)
    assert (q_f_raw[..., 1:] < q_f_raw[..., :-1]).any()


def test_long_rollout_feeds_back_median_not_mean(model, monkeypatch):
    orig_max_tgt = model.max_target_length
    model.max_target_length = 4
    seen_contexts: list[torch.Tensor] = []
    n_q = model.forecaster.tf_icl.nb_quantiles
    median_idx = model._median_quantile_index
    assert median_idx is not None

    def fake_run_forward(series_c, covariates, setting, prediction_length=0, **kwargs):
        seen_contexts.append(series_c.clone())
        # Heavily right-skewed quantiles: median == 2.0, upper tail == 1000.0 (mean >> 2.0).
        out = torch.full((series_c.shape[0], prediction_length, n_q), 2.0, dtype=series_c.dtype)
        out[..., median_idx + 1 :] = 1000.0
        return out

    monkeypatch.setattr(model, "_run_forward", fake_run_forward)
    try:
        y = torch.ones(2, 6)
        model.forecast(y, prediction_length=6, squeeze_output=False)
        assert len(seen_contexts) == 2
        assert seen_contexts[1].shape == (2, 10, 1)
        torch.testing.assert_close(seen_contexts[1][:, :6], y.unsqueeze(-1))
        torch.testing.assert_close(seen_contexts[1][:, 6:], torch.full((2, 4, 1), 2.0))
    finally:
        model.max_target_length = orig_max_tgt


@pytest.mark.parametrize("denormalize", [True, False])
@pytest.mark.parametrize("replace_by_gt", [True, False])
def test_impute_sliding_window_rollout_handles_long_series_and_covars(model, denormalize, replace_by_gt):
    torch.manual_seed(43)
    orig_max_ctx = model.max_context_length
    model.max_context_length = 8
    try:
        for seq_len in (10, 14, 15, 22):
            y = torch.randn(2, seq_len)
            y[0, [1, 5, seq_len - 2]] = torch.nan
            y[1, [3, seq_len // 2]] = torch.nan
            cov = torch.randn(2, seq_len, 2)
            cov[0, 2, 0] = torch.nan

            pt, q = model.impute(
                y,
                covars=cov,
                denormalize=denormalize,
                replace_by_gt=replace_by_gt,
                tta="lite",
                squeeze_output=False,
            )
            assert pt.shape == (2, 1, seq_len, 1)
            assert q.shape == (2, 1, seq_len, 9)
            assert torch.isfinite(pt).all() and torch.isfinite(q).all()
            assert (q[..., 1:] >= q[..., :-1]).all()

            if replace_by_gt:
                obs = ~y.isnan()
                truth = y.unsqueeze(-1)
                if not denormalize:
                    assert isinstance(model.scaler, CustomStandardScaler)
                    truth = model.scaler.transform(truth)
                torch.testing.assert_close(q[:, 0][obs], truth.expand_as(q[:, 0])[obs])
    finally:
        model.max_context_length = orig_max_ctx


def test_impute_sliding_window_keeps_center_and_rejects_large_nan_blocks(model, monkeypatch):
    orig_max_ctx = model.max_context_length
    model.max_context_length = 8  # overlap=2, stride=6
    try:
        # 1. Large contiguous NaN block covering an entire overlap [6:8] must raise ValueError
        y_overlap_nan = torch.randn(2, 14)
        y_overlap_nan[1, 6:8] = torch.nan
        with pytest.raises(ValueError, match="overlap"):
            model.impute(y_overlap_nan, squeeze_output=False)

        # 2. Large contiguous NaN block covering an entire window [0:8] must raise ValueError
        y_win_nan = torch.randn(1, 14)
        y_win_nan[0, 0:8] = torch.nan
        with pytest.raises(ValueError, match="no observed values"):
            model.impute(y_win_nan, squeeze_output=False)

        # 3. Verify exact keep-center stitching: W=8, stride=6, T=15 -> starts=[0, 6, 7], kept=[0:7], [7:10], [10:15]
        n_q = model.imputer.tf_icl.nb_quantiles
        window_idx = 0

        def fake_run_forward(series_c, covariates, setting, **kwargs):
            nonlocal window_idx
            val = float(window_idx)
            window_idx += 1
            return torch.full((series_c.shape[0], series_c.shape[1], n_q), val, dtype=series_c.dtype)

        monkeypatch.setattr(model, "_run_forward", fake_run_forward)
        pt, _ = model.impute(torch.ones(1, 15), denormalize=True, replace_by_gt=False, squeeze_output=False)
        expected = torch.tensor([0.0] * 7 + [1.0] * 3 + [2.0] * 5).view(1, 1, 15, 1)
        torch.testing.assert_close(pt, expected)
    finally:
        model.max_context_length = orig_max_ctx


@pytest.mark.parametrize("denormalize", [True, False])
def test_forecast_multi_context_length_ensemble_averages_denormalized_quantiles(model, denormalize):
    torch.manual_seed(47)
    y = torch.randn(2, 20)
    cov = torch.randn(2, 24, 2)

    _, q_8 = model.forecast(y, covars=cov, prediction_length=4, context_length=8, denormalize=True, squeeze_output=False)
    _, q_16 = model.forecast(y, covars=cov, prediction_length=4, context_length=16, denormalize=True, squeeze_output=False)
    _, q_20 = model.forecast(y, covars=cov, prediction_length=4, context_length=20, denormalize=True, squeeze_output=False)
    expected = (q_8 + q_16 + q_20) / 3.0

    # Unsorted / duplicated / capped lengths should deduplicate cleanly to [8, 16, 20]
    pt_ens, q_ens = model.forecast(
        y,
        covars=cov,
        prediction_length=4,
        context_length=[20, 8, 16, 8, 9999],
        denormalize=denormalize,
        squeeze_output=False,
    )
    assert (q_ens[..., 1:] >= q_ens[..., :-1]).all()
    if not denormalize:
        assert isinstance(model.scaler, CustomStandardScaler)
        expected = model.scaler.transform(expected[:, 0]).unsqueeze(1)
    torch.testing.assert_close(q_ens, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pt_ens, expected.mean(dim=-1, keepdim=True), atol=1e-5, rtol=1e-5)


def test_forecast_multi_context_skips_short_all_nan_windows_and_deduplicates(model, monkeypatch):
    torch.manual_seed(53)
    # Sample 0 is valid for both [6, 14]; sample 1 is all-NaN on the last 8 steps (only valid for 14).
    y = torch.randn(2, 14)
    y[1, -8:] = torch.nan

    _, q_batched = model.forecast(y, prediction_length=4, context_length=[6, 14], squeeze_output=False)
    _, q_s0_6 = model.forecast(y[:1], prediction_length=4, context_length=6, squeeze_output=False)
    _, q_s0_14 = model.forecast(y[:1], prediction_length=4, context_length=14, squeeze_output=False)
    _, q_s1_14 = model.forecast(y[1:], prediction_length=4, context_length=14, squeeze_output=False)

    torch.testing.assert_close(q_batched[0], 0.5 * (q_s0_6[0] + q_s0_14[0]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(q_batched[1], q_s1_14[0], atol=1e-5, rtol=1e-5)

    # All-NaN even on the longest requested window (observations only before -14) must raise ValueError
    y_all_nan = torch.randn(1, 20)
    y_all_nan[0, -14:] = torch.nan
    with pytest.raises(ValueError, match="no observed values"):
        model.forecast(y_all_nan, prediction_length=4, context_length=[6, 14])

    # Validation errors on malformed context_length
    for bad in ([], [8, 0], [8, -2], [True], "8"):
        with pytest.raises(ValueError):
            model.forecast(torch.randn(1, 10), prediction_length=2, context_length=bad)

    # Deduplication: when T <= min(context_lengths), _rollout_f is invoked only once
    calls: list[int | None] = []
    orig_rollout_f = model._rollout_f

    def spy_rollout_f(series_c, covariates, prediction_length, denormalize, context_length=None, **kwargs):
        calls.append(context_length)
        return orig_rollout_f(series_c, covariates, prediction_length, denormalize, context_length, **kwargs)

    monkeypatch.setattr(model, "_rollout_f", spy_rollout_f)
    model.forecast(torch.randn(1, 6), prediction_length=2, context_length=[8, 16, 32], squeeze_output=False)
    assert calls == [6]


def test_v2_linear_detrender_constant_std_and_znorm_nan():
    from tsicl.utils.scaler import CONSTANT_STD_TOL, CustomStandardScaler, LinearDetrender, znorm_nan

    # Strong linear trend -> detrended; constant -> never detrended; noise -> not detrended.
    t = torch.linspace(0.0, 1.0, 32).view(1, 32, 1)
    x_trend = 5.0 + 100.0 * t
    x_const = torch.full((1, 32, 1), 7.0)
    torch.manual_seed(0)
    x_noise = torch.randn(1, 32, 1)
    X = torch.cat([x_trend, x_const, x_noise], dim=0)
    coords = t.expand(3, -1, -1)

    det = LinearDetrender(threshold=0.5)
    det.fit(X, coords)
    assert det.applied.squeeze().tolist() == [True, False, False]
    res = det.transform(X, coords)
    assert res[0].std().item() < 1e-4
    torch.testing.assert_close(det.inv_transform(res, coords), X, atol=1e-4, rtol=1e-4)

    # Constant series with min_std -> std == 1.0 instead of epsilon.
    scaler = CustomStandardScaler(dim=1, epsilon=1e-5, min_std=CONSTANT_STD_TOL)
    scaler.fit(x_const)
    assert scaler.std.item() == 1.0
    assert (scaler.transform(x_const) == 0.0).all()

    # znorm_nan ignores NaN and respects min_std on constant covariates.
    cov = torch.cat([x_const, x_noise], dim=0).unsqueeze(1)  # (2, 1, 32, 1)
    cov[1, 0, [3, 15], 0] = float("nan")
    z = znorm_nan(cov, min_std=CONSTANT_STD_TOL)
    assert (z[0] == 0.0).all()
    assert torch.isnan(z[1, 0, [3, 15], 0]).all()
    assert torch.isfinite(z[1, 0, ~torch.isnan(z[1, 0, :, 0]), 0]).all()


def test_v2_variable_attention_target_only_matches_full():
    from tsicl.model.icl_learning.icl_learning import VariableAttention

    torch.manual_seed(3)
    va = VariableAttention(d_model=64, nhead=4, bias=False).eval()
    x = torch.randn(12, 5, 64)
    with torch.no_grad():
        full = va(x, target_only=False)
        tgt = va(x, target_only=True)
    torch.testing.assert_close(tgt, full[:, :1], atol=1e-5, rtol=1e-5)


def test_v2_tta_presets_sign_flip_and_target_encode(model):
    from tsicl.utils.tta import target_encode

    torch.manual_seed(9)
    # Non-negative integer series -> clip_nonneg + round_int active under tta="lite" / "all"
    y_int = torch.randint(0, 6, (2, 16)).float()
    _, q_lite = model.forecast(y_int, prediction_length=4, tta="lite", squeeze_output=False)
    _, q_all = model.forecast(y_int, prediction_length=4, tta="all", squeeze_output=False)
    for q in (q_lite, q_all):
        assert (q >= 0).all()
        assert torch.equal(q, q.round())
        assert (q[..., 1:] >= q[..., :-1]).all()

    # Sign-flip exactness: forecast(y, sign_flip=True) == 0.5 * (F(y) - F(-y).flip(-1))
    y_signed = torch.randn(2, 16)
    cov = torch.randn(2, 20, 2)
    _, q_pos = model.forecast(y_signed, covars=cov, prediction_length=4, tta="none", sort_quantiles=True, squeeze_output=False)
    _, q_neg = model.forecast(-y_signed, covars=-cov, prediction_length=4, tta="none", sort_quantiles=True, squeeze_output=False)
    _, q_flip = model.forecast(y_signed, covars=cov, prediction_length=4, tta="none", sign_flip=True, sort_quantiles=True, squeeze_output=False)
    torch.testing.assert_close(q_flip, 0.5 * (q_pos - q_neg.flip(-1)), atol=1e-5, rtol=1e-5)

    # Smoothed target encoding for categorical covariates (unseen future category -> context mean)
    past_enc, fut_enc = target_encode([10.0, 20.0, 30.0, 40.0], ["a", "a", "b", "b"], ["a", "unseen"], lam=1.0)
    assert past_enc.shape == (4,) and fut_enc is not None and fut_enc.shape == (2,)
    assert fut_enc[0] == pytest.approx((25.0 + 30.0) / 3.0)
    assert fut_enc[1] == pytest.approx(25.0)


def test_v2_token_budget_oom_halving_and_v1_checkpoint_rejection(model, tmp_path):
    from tsicl.utils.checkpoint import load_checkpoint

    calls = []

    def flaky(a, b):
        calls.append((a, b))
        if b - a > 2:
            raise RuntimeError("CUDA out of memory.")
        return torch.ones(b - a, 4, 2)

    model._budgets["cpu"] = 1000
    with pytest.warns(UserWarning, match="OOM"):
        parts = model._run_slices_with_oom_retry(5, per_batch=5, tokens_per_unit=100, fn=flaky)
    assert torch.cat(parts, dim=0).shape == (5, 4, 2)
    assert calls == [(0, 5), (0, 2), (2, 4), (4, 5)]
    assert model._budgets["cpu"] == 200

    # V1 checkpoint config must be rejected cleanly with ValueError.
    v1_ckpt = tmp_path / "v1.ckpt"
    torch.save({"config": {"encoder": {"channel_mixing": True}, "head": {}}}, v1_ckpt)
    with pytest.raises(ValueError, match="TS-ICL V2"):
        load_checkpoint(model_path=v1_ckpt, allow_auto_download=False)


def test_v2_ragged_high_variate_splits_at_variate_level(model, monkeypatch):
    """Ragged multivariate buckets must batch at variate granularity so token_budget splits single high-variate items."""
    torch.manual_seed(11)
    # 2 ragged series with 8 target variates each (single item per bucket) + 2 past-only covariates:
    items = [
        {
            "target": torch.randn(14, 8),
            "past_covariates": {"c0": torch.randn(14), "c1": torch.randn(14)},
        },
        {
            "target": torch.randn(20, 8),
            "past_covariates": {"c0": torch.randn(20), "c1": torch.randn(20)},
        },
    ]

    # Reference without token budget:
    model.token_budget = None
    ref_p, ref_q = model.forecast(items, prediction_length=4, batch_size=64, tta="none", squeeze_output=False)

    # Tight budget: each variate row has (1 + 2) * (20 + 4) = 72 tokens; budget=200 allows at most 2 variates per call.
    seen_bs: list[int] = []
    orig_rollout_f = model._rollout_f

    def spy_rollout_f(series_c, covariates, prediction_length, denormalize, context_length=None, **kwargs):
        seen_bs.append(series_c.shape[0])
        return orig_rollout_f(series_c, covariates, prediction_length, denormalize, context_length, **kwargs)

    monkeypatch.setattr(model, "_rollout_f", spy_rollout_f)
    model.token_budget = 200
    model._budgets.clear()
    try:
        got_p, got_q = model.forecast(items, prediction_length=4, batch_size=64, tta="none", squeeze_output=False)
    finally:
        model.token_budget = None
        model._budgets.clear()

    assert seen_bs and max(seen_bs) <= 3
    for rp, gp, rq, gq in zip(ref_p, got_p, ref_q, got_q):
        torch.testing.assert_close(gp, rp, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(gq, rq, atol=1e-5, rtol=1e-5)


def test_v2_rope_broadcast_and_dtype_modes():
    from tsicl.model.icl_learning.layers import RotaryEmbedding, apply_rotary_cos_sin

    rope = RotaryEmbedding(dim=32, theta=10_000.0)
    # Shared grid (stride(0) == 0) returns broadcast shape (1, 1, T, D)
    base_pos = torch.linspace(0.0, 8192.0, 40).view(1, 40)
    shared_pos = base_pos.expand(4, -1)
    cos_s, sin_s = rope.compute_cos_sin(shared_pos)
    assert cos_s.shape == (1, 1, 40, 32) and sin_s.shape == (1, 1, 40, 32)
    assert cos_s.dtype == torch.float32

    # Per-sample irregular grid returns (B, 1, T, D)
    per_sample_pos = base_pos.repeat(4, 1) + torch.arange(4).view(4, 1) * 0.5
    cos_p, sin_p = rope.compute_cos_sin(per_sample_pos)
    assert cos_p.shape == (4, 1, 40, 32) and sin_p.shape == (4, 1, 40, 32)

    # BF16 fast rotation matches FP32 rotation to BF16 precision
    torch.manual_seed(0)
    t_f32 = torch.randn(4, 2, 40, 32)
    out_f32 = apply_rotary_cos_sin(t_f32, cos_s, sin_s)
    out_bf16 = apply_rotary_cos_sin(t_f32.to(torch.bfloat16), cos_s.to(torch.bfloat16), sin_s.to(torch.bfloat16))
    assert out_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(out_bf16.float(), out_f32, atol=2e-2, rtol=2e-2)


def test_v2_compile_preserves_state_dict_and_matches_eager():
    torch.manual_seed(0)
    eager = TSICL(model_path="tests/tsicl-dummy.ckpt", allow_auto_download=False, device="cpu", token_budget=None, compile=False)
    state = {k: v.clone() for k, v in eager.forecaster.state_dict().items()}

    compiled = TSICL(model_path="tests/tsicl-dummy.ckpt", allow_auto_download=False, device="cpu", token_budget=None, compile=True)
    assert list(compiled.forecaster.state_dict().keys()) == list(state.keys())
    compiled.forecaster.load_state_dict(state)

    y = torch.randn(2, 16)
    cov = torch.randn(2, 20, 2)
    ep, eq = eager.forecast(y, covars=cov, prediction_length=4, tta="none", squeeze_output=False)
    cp, cq = compiled.forecast(y, covars=cov, prediction_length=4, tta="none", squeeze_output=False)
    torch.testing.assert_close(cp, ep, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(cq, eq, atol=1e-4, rtol=1e-4)



