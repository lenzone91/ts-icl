"""Both attention implementations must preserve the target channel."""

import pytest
import torch

from tsicl.layers import VariableAttention2D


@pytest.mark.parametrize("channels", [4, 65])
def test_target_only_matches_full_attention(channels):
    torch.manual_seed(42)
    layer = VariableAttention2D(16).eval()
    x = torch.randn(2, channels, 3, 16)
    mask = torch.rand(2, channels, 3) > 0.3
    mask[0, :, 0] = False
    full = layer(x, kv_mask=mask)
    target = layer(x, kv_mask=mask, target_only=True)
    torch.testing.assert_close(target, full[:, :1])
