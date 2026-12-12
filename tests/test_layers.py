"""Variable masks and timestamp alignment in the shared decoder."""

import torch

from tsicl.covariates import ChannelBlock, HorizonRead


def test_local_read_only_uses_the_matching_timestamp():
    torch.manual_seed(42)
    layer = HorizonRead(16, 4, 0)
    decoded = torch.randn(2, 4, 7, 16, requires_grad=True)
    local = torch.randn(2, 3, 7, 16, requires_grad=True)
    valid = torch.tensor([[True, False, False, False], [True, True, True, False]])
    result = layer(decoded, valid, local)
    torch.testing.assert_close(result[0], decoded[0, 0])
    result[1, 3].square().sum().backward()
    assert local.grad[1, :2, 3].abs().sum() > 0
    assert local.grad[1, 2].count_nonzero() == 0
    assert local.grad[:, :, :3].count_nonzero() == local.grad[:, :, 4:].count_nonzero() == 0
    assert local.grad[0].count_nonzero() == 0


def test_channel_block_masks_invalid_variables_in_mixed_batch():
    torch.manual_seed(42)
    block = ChannelBlock(16, 4, 32, 0)
    z = torch.randn(2, 3, 12, 16, requires_grad=True)
    valid = torch.tensor([[True, False, False], [True, True, False]])
    out = block(z, valid)
    torch.testing.assert_close(out[0, 0], block(z[:1, :1], valid[:1, :1])[0, 0])
    out[:, 0].square().mean().backward()
    assert z.grad[~valid].count_nonzero() == 0
    assert z.grad[1, 1].abs().max() > 0
