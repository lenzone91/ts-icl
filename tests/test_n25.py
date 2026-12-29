"""Contracts for the opt-in shared memory reader."""

import torch

from tsicl import TSICL, Perceiver, PerceiverConfig
from tsicl.lag_memory import LagMemory


def test_n25_integration(tmp_path):
    torch.manual_seed(101)

    def create(name):
        return Perceiver(PerceiverConfig(experiment=name, num_latent_layers=1))

    old = create("N24Linear")
    model = create("N25Memory")
    mismatch = model.load_state_dict(old.state_dict(), strict=False)
    assert not mismatch.unexpected_keys
    assert all(k.startswith("memory.") for k in mismatch.missing_keys)
    assert model.count_parameters() - old.count_parameters() == 3204
    t = torch.arange(528.0).view(1, -1, 1).expand(2, -1, -1)
    x = torch.randn(2, 512, 1)
    c = torch.randn(2, 3, 528, 1)
    c[:, 1, 512:] = torch.nan
    x[:, 13:19] = torch.nan
    args = (x, t[:, :512], t[:, 512:])
    with torch.no_grad():
        torch.testing.assert_close(
            old(*args, series_covar=c), model(*args, series_covar=c), rtol=0, atol=0
        )
        model.memory.output.weight.normal_(0, 0.1)
    y = torch.randn(2, 16, 1)
    pred, _ = model(*args, series_covar=c, labels=y)
    assert torch.isfinite(pred).all() and (pred.diff(dim=-1) >= 0).all()
    pred.mean().backward()
    for layer in (
        model.memory.trace,
        model.memory.keys[0],
        model.memory.output,
        model.triplet,
    ):
        assert layer.weight.grad.isfinite().all() and layer.weight.grad.abs().max() > 0
    file = tmp_path / "model.ckpt"
    torch.save(
        TSICL.from_model(model, device="cpu").checkpoint_payload(model.state_dict()),
        file,
    )
    restored = TSICL(file, device="cpu").forecaster
    with torch.no_grad():
        other, _ = restored(*args, series_covar=c[:, [2, 0, 1]], labels=-y)
        torch.testing.assert_close(pred, other, rtol=1e-4, atol=1e-4)


def test_lag_memory_masks_order_and_future():
    torch.manual_seed(42)
    m = LagMemory(8, 6)
    with torch.no_grad():
        m.output.weight.copy_(torch.eye(6))
    t = torch.arange(-255, 1).float()[None, :, None]
    q = torch.arange(1, 9).float()[None, :, None]
    x = torch.randn(1, 264, 8)
    y = torch.randn(1, 256)
    seen = torch.ones_like(y, dtype=torch.bool)
    out = m(x, y, seen, t, q)
    assert out.abs().max() > 0
    x[:, 256:] = torch.nan
    torch.testing.assert_close(m(x, y, seen, t, q.flip(1)), out.flip(1))
    assert m(x, y, ~seen, t, q).count_nonzero() == 0
    assert m(x, y, seen, t * 2, q).count_nonzero() == 0
    assert m(x, y, seen, t, q + 0.5).count_nonzero() == 0
    assert m(x[:, :32], y[:, :32], seen[:, :32], t[:, :32], q).count_nonzero() == 0


def test_reader_known_lag_and_missing_value(monkeypatch):
    memory = LagMemory(8, 6)
    with torch.no_grad():
        memory.output.weight.copy_(torch.eye(6))

    def select(tokens, seen, h):
        return torch.tensor([[[365], [500]]]), torch.tensor([[[0.75], [0.25]]])

    monkeypatch.setattr(memory, "select", select)
    x = torch.zeros(1, 1024, 8)
    y = torch.arange(1024, dtype=torch.float32)[None]
    t = (y - 1023)[..., None]
    q = torch.tensor([[[1.0], [3.0], [2.0]]])
    seen = torch.ones_like(y, dtype=torch.bool)
    seen[:, -364] = False
    result = memory(x, y, seen, t, q)
    torch.testing.assert_close(
        result[0, :, 0], torch.tensor([659.0, 661.0, 0.0]) * 0.75
    )
    torch.testing.assert_close(
        result[0, :, 1], torch.tensor([524.0, 526.0, 525.0]) * 0.25
    )
    torch.testing.assert_close(result[0, :, 4], torch.tensor([0.75, 0.75, 0.0]))
