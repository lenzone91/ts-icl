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


def test_temporal_latent_decoder_reordered_horizon_matmul_and_broadcasting():
    """Verify W_o @ V reordering for H > 64, permutation invariance, and non-uniform grids."""
    from tsicl.layers import TemporalLatentDecoder

    torch.manual_seed(13)
    dec = TemporalLatentDecoder(64, 4, 0.0)
    kv = torch.randn(6, 8, 64, requires_grad=True)
    # 1. Uniform grid (bt == 1): split H=96 into two H=48 chunks (standard path).
    q_coords = torch.arange(1.0, 97.0).view(1, 96, 1).expand(2, -1, -1)
    kv_coords = torch.linspace(-63.0, 96.0, 8).view(1, 8, 1).expand(2, -1, -1)

    fast = dec(kv, q_coords, kv_coords)
    ref = torch.cat(
        (dec(kv, q_coords[:, :48], kv_coords), dec(kv, q_coords[:, 48:], kv_coords)),
        dim=1,
    )
    torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-5)

    # 2. Permutation invariance along horizon H.
    perm = torch.randperm(96)
    torch.testing.assert_close(dec(kv, q_coords[:, perm], kv_coords), fast[:, perm], atol=1e-5, rtol=1e-5)

    # 3. Non-uniform batch grid (1 < bt == B < BK): matches per-sample bt == BK evaluation.
    q_var = torch.stack((torch.arange(1.0, 97.0), torch.arange(1.0, 97.0) * 1.5), dim=0).unsqueeze(-1)
    kv_var = torch.stack((torch.linspace(-63.0, 96.0, 8), torch.linspace(-120.0, 144.0, 8)), dim=0).unsqueeze(-1)
    grouped = dec(kv, q_var, kv_var)
    per_chan = dec(kv, q_var.repeat_interleave(3, dim=0), kv_var.repeat_interleave(3, dim=0))
    torch.testing.assert_close(grouped, per_chan, atol=1e-5, rtol=1e-5)

    grouped.square().mean().backward()
    for p in dec.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0


def test_temporal_latent_decoder_resolves_future_anchors_when_t_gg_h_and_respects_mask():
    """Verify log-time bias resolves future anchors at T=4096, H=24 and kv_mask excludes padded slots."""
    from tsicl.layers import TemporalLatentDecoder

    torch.manual_seed(29)
    dec = TemporalLatentDecoder(64, 8, 0.0).eval()
    # Long context T=4096 vs short horizon H=24.
    kv = torch.zeros(1, 32, 64)
    kv[0, 24] = torch.randn(64)
    kv[0, 31] = torch.randn(64)
    hist_anc = torch.linspace(-4095.0, 0.0, 24)
    fut_anc = 1.0 + (torch.arange(8, dtype=torch.float32) + 0.5) / 8.0 * 23.0
    kc = torch.cat((hist_anc, fut_anc)).view(1, 32, 1)
    qc = torch.arange(1.0, 25.0).view(1, 24, 1)
    # Zero out score/time content so only Gaussian distance bias differentiates step 1 vs step 24.
    with torch.no_grad():
        dec.score_proj.weight.zero_()
        dec.time_score_proj.weight.zero_()
        dec.query_time_proj.weight.zero_()
        out = dec(kv, qc, kc)
    assert (out[0, 0] - out[0, -1]).abs().max().item() > 0.05

    # Masked-out anchors must have strictly zero influence on output.
    kv_alt = kv.clone()
    kv_alt[0, :12] = 999.0
    mask = torch.ones(1, 32, dtype=torch.bool)
    mask[0, :12] = False
    with torch.no_grad():
        torch.testing.assert_close(dec(kv, qc, kc, kv_mask=mask), dec(kv_alt, qc, kc, kv_mask=mask))


def test_fused_target_read_matches_separate_heads_and_univariate_shortcut():
    """Verify O(1) univariate shortcut, channel identity, usable_only, dynamic PeriodicRetrieval, and fused read."""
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
    uni_fast = ret(q, target, empty_cov, empty_obs, ctx, mask)
    uni_ref = ret._read(torch.zeros(2, 12, 1), torch.zeros(2, 40, 1), target, mask, scale=1.0)
    torch.testing.assert_close(uni_fast, uni_ref, atol=1e-5, rtol=1e-5)

    # Multivariate C == 3: fused read vs separate calls, with learned channel latents.
    cov = torch.randn(2, 3, 52, 16)
    obs = torch.rand(2, 3, 52) > 0.2
    cov_lat = torch.randn(2, 3, 32)
    fused = fused_target_read(ret, per, q, target, cov, obs, ctx, qry, mask, cov_latents=cov_lat)
    separate = ret(q, target, cov, obs, ctx, mask, cov_latents=cov_lat) + per(q, target, ctx, qry, mask)
    torch.testing.assert_close(fused, separate, atol=1e-5, rtol=1e-5)

    # Channel identity preservation: (a, b) vs (b, a) produce distinct per-channel similarities.
    a = torch.randn(1, 1, 1, 16)
    b_vec = torch.randn(1, 1, 1, 16)
    past_t = torch.cat(
        (torch.cat((a, b_vec), dim=1), torch.cat((b_vec, a), dim=1)), dim=2
    )  # (1, C=2, T=2, 16)
    fut_t = torch.cat((a, b_vec), dim=1)  # (1, C=2, H=1, 16)
    cov_id = torch.cat((past_t, fut_t), dim=2)
    obs_id = torch.ones(1, 2, 3, dtype=torch.bool)
    ctx_id = torch.tensor([[[-1.0], [0.0]]])
    q_id, k_id = ret.query_key(q[:1, :1], cov_id, obs_id, ctx_id, 2)
    scores = torch.bmm(q_id, k_id.transpose(1, 2))
    assert not torch.allclose(scores[0, 0, 0], scores[0, 0, 1])

    # Proposition 1 in CovariateRetrieval: adding a past-only duplicate must not alter output.
    dup = cov[:, :1].clone()
    dup_obs = obs[:, :1].clone()
    dup_obs[:, :, 40:] = False
    cov_dup = torch.cat((cov, dup), dim=1)
    obs_dup = torch.cat((obs, dup_obs), dim=1)
    cov_lat_dup = torch.cat((cov_lat, torch.randn(2, 1, 32)), dim=1)
    torch.testing.assert_close(
        ret(q, target, cov_dup, obs_dup, ctx, mask, cov_latents=cov_lat_dup),
        ret(q, target, cov, obs, ctx, mask, cov_latents=cov_lat),
        atol=1e-5,
        rtol=1e-5,
    )

    # PeriodicRetrieval adapts dynamically to q (series-conditioned weights).
    with torch.no_grad():
        per.ctrl.weight.normal_(std=0.2)
        out1 = per(q, target, ctx, qry, mask)
        out2 = per(q + 3.0, target, ctx, qry, mask)
    assert not torch.allclose(out1, out2)

