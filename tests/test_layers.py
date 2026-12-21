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


def test_horizon_read_single_covariate_shortcut_matches_sdpa():
    """For c == 1, softmax([score]) == 1 identically in forward and backward."""
    torch.manual_seed(7)
    layer = HorizonRead(16, 4, 0.0)
    decoded = torch.randn(2, 2, 7, 16, requires_grad=True)
    local = torch.randn(2, 1, 7, 16, requires_grad=True)
    valid = torch.tensor([[True, False], [True, True]])

    actual = layer(decoded, valid, local)

    # Reference via explicit MultiheadCrossAttention.
    cov = decoded[:, 1:] + local
    q = layer.norm_q(decoded[:, 0]).reshape(2 * 7, 1, 16)
    kv = layer.norm_kv(cov.transpose(1, 2).reshape(2 * 7, 1, 16))
    mask = valid[:, 1:][:, None, :].expand(2, 7, 1).reshape(2 * 7, 1)
    expected = decoded[:, 0] + layer.attn(q, kv, kv_mask=mask).view(2, 7, 16).masked_fill(
        ~valid[:, 1:].any(dim=1)[:, None, None], 0
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    g_act = torch.autograd.grad(actual.square().sum(), (decoded, local, layer.attn.kv_proj.weight, layer.attn.out_proj.weight), retain_graph=True)
    g_exp = torch.autograd.grad(expected.square().sum(), (decoded, local, layer.attn.kv_proj.weight, layer.attn.out_proj.weight))
    for ga, ge in zip(g_act, g_exp, strict=True):
        torch.testing.assert_close(ga, ge, atol=1e-5, rtol=1e-4)


def test_low_decoder_reordered_horizon_matmul_matches_standard():
    """Verify W_o @ V reordering for H > 64 matches standard W_o(attn @ V)."""
    from tsicl.layers import LowDecoder

    torch.manual_seed(13)
    dec = LowDecoder(64, 4, 0.0)
    kv = torch.randn(6, 8, 64, requires_grad=True)
    # Mix uniform and non-uniform batch time coordinates.
    q_coords = torch.arange(1.0, 97.0).view(1, 96, 1).expand(2, -1, -1)
    kv_coords = torch.linspace(-63.0, 96.0, 8).view(1, 8, 1).expand(2, -1, -1)

    fast = dec(kv, q_coords, kv_coords)
    # Reference by splitting H=96 into two H=48 chunks (which take the non-reordered path).
    ref = torch.cat(
        (dec(kv, q_coords[:, :48], kv_coords), dec(kv, q_coords[:, 48:], kv_coords)),
        dim=1,
    )
    torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-5)
    fast.square().mean().backward()
    for p in dec.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0


def test_fused_target_read_matches_separate_heads_and_univariate_shortcut():
    """Verify O(1) univariate shortcut and 2-head fused retrieval match standalone modules."""
    from tsicl.retrieval import CovariateRetrieval, PeriodicRetrieval, fused_target_read

    torch.manual_seed(21)
    ret = CovariateRetrieval(32, 16)
    per = PeriodicRetrieval(32, 16)
    q = torch.randn(2, 12, 32)
    target = torch.randn(2, 40, 16, requires_grad=True)
    ctx = torch.arange(-39.0, 1.0).view(1, 40, 1).expand(2, -1, -1)
    qry = torch.arange(1.0, 13.0).view(1, 12, 1).expand(2, -1, -1)
    mask = torch.rand(2, 40) > 0.2
    mask[:, -1] = True

    # Univariate C == 0: O(1) mean shortcut vs explicit zero-key SDPA.
    empty_cov = torch.empty(2, 0, 40, 16)
    empty_obs = torch.empty(2, 0, 40, dtype=torch.bool)
    uni_fast = ret(q, target, empty_cov, empty_obs, mask)
    uni_ref = ret._read(ret.query(q), torch.zeros(2, 40, 16), target, mask)
    torch.testing.assert_close(uni_fast, uni_ref, atol=1e-5, rtol=1e-5)

    # Multivariate C == 3: fused 2-head SDPA vs separate calls.
    cov = torch.randn(2, 3, 52, 16)
    obs = torch.rand(2, 3, 52) > 0.2
    fused = fused_target_read(ret, per, q, target, cov, obs, ctx, qry, mask)
    separate = ret(q, target, cov, obs, mask) + per(target, ctx, qry, mask)
    torch.testing.assert_close(fused, separate, atol=1e-5, rtol=1e-5)

