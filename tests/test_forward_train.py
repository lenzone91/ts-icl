"""Unit tests for `TSICL.from_config` and `TSICL.forward_train` (V2)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tsicl import TSICL
from tsicl.utils.checkpoint import load_checkpoint

DUMMY_CKPT = Path(__file__).parent / "tsicl-dummy.ckpt"


def _make_batch(
    *,
    bs: int = 2,
    t_ctx: int = 48,
    t_q: int = 12,
    cov_mode: str = "none",
    holes: bool = False,
    all_nan_cov: bool = False,
):
    g = torch.Generator().manual_seed(42)
    t = torch.linspace(0.0, 4.0, t_ctx + t_q).view(1, -1, 1)
    # Include a strong linear trend on sample 0 so LinearDetrender activates when enabled.
    trend = torch.tensor([[[3.0]], [[0.1]]])[:bs] * t
    full = trend + torch.sin(3.0 * t) + 0.1 * torch.randn(bs, t_ctx + t_q, 1, generator=g)
    series_c = full[:, :t_ctx].clone()
    target_fut = full[:, t_ctx:].clone()
    if holes:
        series_c[:, 5:12, :] = torch.nan

    cov = None
    if cov_mode == "known":
        cov = torch.randn(bs, 2, t_ctx + t_q, 1, generator=g)
    elif cov_mode == "past":
        cov = torch.randn(bs, 2, t_ctx, 1, generator=g)
    elif cov_mode == "mixed":
        cov = torch.randn(bs, 3, t_ctx + t_q, 1, generator=g)
        cov[:, 1:, t_ctx:, :] = torch.nan
    if cov is not None and all_nan_cov:
        cov[:, 0, :, :] = torch.nan
    return series_c, target_fut, cov


def test_from_config_matches_checkpoint_weights():
    ckpt = load_checkpoint(model_path=DUMMY_CKPT, allow_auto_download=False)
    pipe_from_ckpt = TSICL(model_path=DUMMY_CKPT, allow_auto_download=False, device="cpu")
    pipe_from_cfg = TSICL.from_config(
        ckpt["config"],
        forecaster_state_dict=pipe_from_ckpt.forecaster.state_dict(),
        imputer_state_dict=pipe_from_ckpt.imputer.state_dict(),
        device="cpu",
    )
    series_c, target_fut, cov = _make_batch(cov_mode="known")
    with torch.no_grad():
        p1, y1 = pipe_from_ckpt.forward_train(series_c, target_fut, cov)
        p2, y2 = pipe_from_cfg.forward_train(series_c, target_fut, cov)
    assert torch.allclose(p1, p2, atol=1e-6)
    assert torch.allclose(y1, y2, atol=1e-6)


@pytest.mark.parametrize("detrend_threshold", [None, 0.5])
@pytest.mark.parametrize("cov_mode", ["none", "known", "past", "mixed"])
def test_forward_train_matches_inference_run_forward(detrend_threshold, cov_mode):
    pipe = TSICL(
        model_path=DUMMY_CKPT,
        allow_auto_download=False,
        detrend_threshold=detrend_threshold,
        device="cpu",
    )
    series_c, target_fut, cov = _make_batch(cov_mode=cov_mode, holes=True)
    with torch.no_grad():
        preds_asinh, y_asinh = pipe.forward_train(series_c, target_fut, cov, return_asinh=True)
        preds_norm, y_norm = pipe.forward_train(series_c, target_fut, cov, return_asinh=False)
        assert torch.allclose(torch.sinh(preds_asinh), preds_norm, atol=1e-5)
        assert torch.allclose(torch.asinh(y_norm), y_asinh, atol=1e-5)

        if detrend_threshold is None:
            ref = pipe._run_forward(
                series_c,
                cov,
                setting="forecasting",
                prediction_length=target_fut.shape[1],
                denormalize=False,
            )
            assert torch.allclose(preds_norm, ref, atol=1e-5)


@pytest.mark.parametrize(
    ("cov_mode", "holes", "irregular", "all_nan_cov"),
    [
        ("none", False, False, False),
        ("none", True, True, False),
        ("known", False, False, False),
        ("known", True, False, True),
        ("past", False, True, False),
        ("mixed", True, True, True),
    ],
)
def test_forward_train_backward_finite_all_regimes(cov_mode, holes, irregular, all_nan_cov):
    ckpt = load_checkpoint(model_path=DUMMY_CKPT, allow_auto_download=False)
    pipe = TSICL.from_config(ckpt["config"], device="cpu")
    pipe.forecaster.train()

    t_ctx, t_q = 48, 12
    series_c, target_fut, cov = _make_batch(
        t_ctx=t_ctx, t_q=t_q, cov_mode=cov_mode, holes=holes, all_nan_cov=all_nan_cov
    )

    coords_c = query_coords = coords_covar = None
    if irregular:
        g = torch.Generator().manual_seed(7)
        dt = torch.empty(2, t_ctx + t_q - 1, 1).uniform_(0.3, 2.5, generator=g)
        tau = torch.cat([torch.zeros(2, 1, 1), dt.cumsum(dim=1)], dim=1)
        query_coords = tau / tau[:, -1:, :].clamp_min(1e-6)
        coords_c = query_coords[:, :t_ctx]
        if cov is not None:
            coords_covar = query_coords if cov.shape[-2] > t_ctx else coords_c

    pipe.forecaster.zero_grad(set_to_none=True)
    preds, y_target = pipe.forward_train(
        series_c,
        target_fut,
        cov,
        coords_c=coords_c,
        query_coords=query_coords,
        coords_covar=coords_covar,
        return_asinh=True,
    )
    assert preds.shape == (2, t_q, pipe.forecaster.tf_icl.nb_quantiles)
    assert y_target.shape == (2, t_q, 1)
    assert torch.isfinite(preds).all() and torch.isfinite(y_target).all()

    loss = (preds - y_target).abs().mean()
    loss.backward()
    grads = [p.grad for p in pipe.forecaster.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(gr).all() for gr in grads)


def test_forward_train_imputation_backward():
    ckpt = load_checkpoint(model_path=DUMMY_CKPT, allow_auto_download=False)
    pipe = TSICL.from_config(ckpt["config"], device="cpu")
    pipe.imputer.train()

    series_c, _, cov = _make_batch(t_ctx=48, t_q=1, cov_mode="past", holes=False)
    gt = series_c.clone()
    series_masked = series_c.clone()
    series_masked[:, 10:20, :] = torch.nan

    pipe.imputer.zero_grad(set_to_none=True)
    preds, y_target = pipe.forward_train(series_masked, gt, cov, setting="imputation")
    assert preds.shape == (2, 48, pipe.imputer.tf_icl.nb_quantiles)
    assert y_target.shape == (2, 48, 1)
    loss = (preds - y_target).abs().mean()
    loss.backward()
    grads = [p.grad for p in pipe.imputer.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(gr).all() for gr in grads)
