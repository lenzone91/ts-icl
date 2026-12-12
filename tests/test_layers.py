"""Per-channel binding, independent attention masks and target-only updates."""

import torch

from tsicl.covariates import FutureEncoder, TargetBlock


def test_future_queries_read_only_their_own_history():
    torch.manual_seed(42)
    layer = FutureEncoder(5, 16, 4, 32, 0)
    history = torch.randn(2, 3, 12, 16, requires_grad=True)
    tokens = torch.randn(2, 3, 7, 16, requires_grad=True)
    observed = torch.ones(2, 3, 7, dtype=torch.bool)
    observed[1, 2, 3] = False
    steps = torch.arange(7.0).reshape(1, 7, 1).expand(2, -1, -1)
    result = layer(tokens, observed, steps, history)
    assert result.shape == (2, 3, 5, 16)
    result[1, 2].square().sum().backward()
    assert history.grad[1, 2].abs().sum() > 0
    assert history.grad[0].count_nonzero() == history.grad[1, :2].count_nonzero() == 0
    assert tokens.grad[1, 2, 3].count_nonzero() == 0
    assert tokens.grad[1, 2, 4].abs().sum() > 0


def test_empty_memories_are_identity_reads_with_zero_gradients():
    torch.manual_seed(42)
    block = TargetBlock(16, 4, 32, 0)
    x = torch.randn(3, 12, 16)
    past = torch.randn(3, 24, 16, requires_grad=True)
    future = torch.randn(3, 8, 16, requires_grad=True)
    pm = torch.ones(3, 24, dtype=torch.bool)
    fm = torch.ones(3, 8, dtype=torch.bool)
    pm[0] = False
    fm[:2] = False
    out = block(x, past, pm, future, fm)
    torch.testing.assert_close(out[0], block(x)[0])
    torch.testing.assert_close(out[1], block(x, past, pm)[1])
    out.square().mean().backward()
    assert past.grad[0].count_nonzero() == future.grad[:2].count_nonzero() == 0
    assert future.grad[2].abs().max() > 0
