import pytest
import torch

from tsicl import TSICL, Perceiver, PerceiverConfig


@pytest.mark.parametrize("experiment", ["N21Moment", "N22AC"])
def test_moment_mask_order_and_checkpoint(tmp_path, experiment):
    torch.manual_seed(42)
    model = Perceiver(PerceiverConfig(experiment=experiment, num_latent_layers=1))
    for name in (
        "retrieve",
        "periodic_read",
        "innovation_ridge",
        "context_proj",
        "direct_proj",
    ):
        assert not hasattr(model, name)
    time = torch.arange(-95, 13).float()[None, :, None].expand(2, -1, -1)
    target = torch.randn(2, 96, 1)
    target[:, ::11] = torch.nan
    cov = torch.randn(2, 3, 108, 1)
    cov[:, 0, 96:] = torch.nan
    cov[:, 1, ::7] = torch.nan
    pred = model(target, time[:, :96], time[:, 96:], series_covar=cov)
    assert pred.isfinite().all()
    pred.mean().backward()
    assert model.bank.frame.proj[0].weight.grad.abs().max() > 0
    if experiment == "N22AC":
        layer = model.bank.frame.proj[0]
        assert layer.weight.grad[:, 96:].abs().max() > 0
        with torch.no_grad():
            layer.weight[:, 96:].normal_(0, 0.05)
            pred = model(target, time[:, :96], time[:, 96:], series_covar=cov)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    artifact = tmp_path / "moment.ckpt"
    torch.save(
        TSICL.from_model(model, device="cpu").checkpoint_payload(model.state_dict()),
        artifact,
    )
    restored = TSICL(artifact, device="cpu").forecaster
    order = torch.randperm(12)
    shuffled = torch.cat((cov[:, :, :96], cov[:, :, 96:][:, :, order]), dim=2)
    with torch.no_grad():
        actual = restored(
            target, time[:, :96], time[:, 96:][:, order], series_covar=shuffled
        )
        torch.testing.assert_close(actual, pred[:, order], atol=5e-5, rtol=5e-5)
        plain = restored(target, time[:, :96], time[:, 96:])
        missing = restored(
            target, time[:, :96], time[:, 96:], series_covar=cov.fill_(torch.nan)
        )
        torch.testing.assert_close(missing, plain, atol=5e-5, rtol=5e-5)
