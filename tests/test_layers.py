"""Attention isolation and cache lifetime."""

import torch

from tsicl import Perceiver, PerceiverConfig


def test_cache_shared_across_blocks_and_query_permutation():
    torch.manual_seed(42)
    model = Perceiver(
        PerceiverConfig(
            d_model=32, nhead=4, d_ff=64, num_latents=7, num_latent_layers=3
        )
    ).eval()
    x = torch.randn(2, 23, 1)
    t = torch.arange(23.0).view(1, -1, 1).expand(2, -1, -1)
    q = torch.tensor([27.0, 24.0, 32.0]).view(1, -1, 1).expand(2, -1, -1)
    cov = torch.randn(2, 2, 26, 1)
    calls = []
    with model.kv.register_forward_hook(lambda _, args, out: calls.append(out.shape)):
        out = model(x, t, q, series_covar=cov)
    assert len(calls) == 2  # one history cache and one compact future cache
    shuffled = torch.cat((cov[:, :, :23], cov[:, :, 23:].flip(2)), 2)
    torch.testing.assert_close(
        out, model(x, t, q.flip(1), series_covar=shuffled).flip(1)
    )
    # Without future covariates, each query stays strictly independent of other queries.
    out_past = model(x, t, q, series_covar=cov[:, :, :23])
    torch.testing.assert_close(
        out_past[:, :1], model(x, t, q[:, :1], series_covar=cov[:, :, :23])
    )


def test_checkpointing_preserves_gradients_and_cache():
    torch.manual_seed(42)
    model = Perceiver(
        PerceiverConfig(
            d_model=32, nhead=4, d_ff=64, num_latents=8, num_latent_layers=2
        )
    )
    t = torch.arange(35.0).view(1, -1, 1)
    x = torch.randn(1, 32, 1)
    cov = torch.randn(1, 2, 35, 1)

    def run(threshold):
        model.cfg.latent_checkpoint_threshold = threshold
        model.zero_grad(set_to_none=True)
        calls = []
        with model.kv.register_forward_hook(
            lambda _, args, out: calls.append(out.shape)
        ):
            pred = model(x, t[:, :32], t[:, 32:], series_covar=cov)
            pred.square().mean().backward()
        assert len(calls) == 2
        return [p.grad.clone() for p in model.parameters()]

    torch.testing.assert_close(run(0), run(4096))
