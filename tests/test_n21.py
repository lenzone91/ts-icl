import pytest
import torch

from tsicl import TSICL, Perceiver, PerceiverConfig


@pytest.mark.parametrize("experiment", ["N21Moment", "N22AC", "N24Linear"])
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
    if experiment == "N24Linear":
        assert model.triplet.weight.grad.abs().max() > 0
    if experiment != "N21Moment":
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


@torch.no_grad()
def test_linear_mixer_keeps_target_and_uses_one_stream():
    def build(experiment):
        torch.manual_seed(42)
        model = Perceiver(PerceiverConfig(experiment=experiment, num_latent_layers=1))
        return TSICL.from_model(model.eval(), device="cpu")

    ac, linear = build("N22AC"), build("N24Linear")
    x = torch.randn(2, 128, 1)
    x[0, 10:20] = torch.nan
    y = torch.randn(2, 16, 1)
    cov = torch.randn(2, 3, 144, 1)
    cov[:, 0, 128:] = torch.nan
    torch.testing.assert_close(linear.forward_train(x, y)[0], ac.forward_train(x, y)[0])
    sizes = []
    hook = linear.forecaster.joint.register_forward_pre_hook(
        lambda _, args: sizes.append(args[0].size(1))
    )
    pred = linear.forward_train(x, y, cov)[0]
    hook.remove()
    assert sizes == [1]
    padded = torch.cat((cov[:, [2, 0, 1]], torch.full_like(cov[:, :1], torch.nan)), 1)
    torch.testing.assert_close(pred, linear.forward_train(x, -y, padded)[0], atol=5e-5, rtol=5e-5)
    assert not torch.equal(pred, linear.forward_train(x, y, cov[:, :, :128])[0])


def test_linear_prunes_unused_attention_and_loads_prototype(tmp_path):
    model = Perceiver(PerceiverConfig(experiment="N24Linear"))
    assert model.horizon_read is None
    assert all(block.channel_attn is None for block in model.lat_blocks)
    assert model.role_emb.size(0) == 1
    ac = Perceiver(PerceiverConfig(experiment="N22AC"))
    assert ac.count_parameters() - model.count_parameters() == 3_148_128
    state = ac.state_dict()
    state.update(model.state_dict())
    state["role_emb"] = torch.cat((model.role_emb.detach(), ac.role_emb[1:].detach()))
    payload = TSICL.from_model(model, device="cpu").checkpoint_payload(state)
    payload["cfg"].update(experiment="N22AC", early_mix="linear")
    path = tmp_path / "linear.ckpt"
    torch.save(payload, path)
    restored = TSICL(path, device="cpu").forecaster
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
