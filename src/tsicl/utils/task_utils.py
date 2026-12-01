from typing import Dict

import torch


def prepare_context_tensors(
    grid: torch.Tensor,
    series_c: torch.Tensor,
    covariates: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Filter out NaN target timesteps and align context tensors to a common length.

    Parameters
    ----------
    grid : torch.Tensor
        Raw time grid of shape `(bs, T, 1)`.

    series_c : torch.Tensor
        Tensor of past values of shape `(bs, T, 1)`.

    covariates : torch.Tensor, optional
        Tensor of covariates of shape `(bs, C, T, 1)`.

    Returns
    -------
    out : Dict[str, torch.Tensor]
        Dict with keys `coords_c`, `series_c`, and (if supplied) `covar_c`,
        all aligned to `(bs, [C,] max_context_len, 1)` with no NaNs in `series_c`.
    """
    assert series_c.ndim == 3 and series_c.shape[-1] == 1
    assert grid.shape[1] == series_c.shape[1]
    if covariates is not None:
        assert covariates.shape[-2] == series_c.shape[-2]

    # Fast-path when no target value in the batch is NaN (avoids Python loop + GPU->CPU syncs):
    missing = torch.isnan(series_c[..., 0])  # (B, T)
    if not missing.any():
        out = {"series_c": series_c, "coords_c": grid}
        if covariates is not None:
            out["covar_c"] = covariates
        return out

    bs, seq_len = missing.shape
    max_context_len = seq_len - int(missing.sum(dim=1).min().item())

    # Build a (B, max_context_len) index matrix of observed timesteps per sample,
    # padding sparser samples by sampling with replacement from their observed timesteps.
    idx_rows = []
    for i in range(bs):
        valid = torch.where(~missing[i])[0]
        if valid.numel() == 0:
            raise ValueError("Cannot prepare context tensors: at least one sample contains only NaNs.")
        if valid.numel() < max_context_len:
            gen = torch.Generator().manual_seed(42)
            extra_pos = torch.randint(0, valid.numel(), (max_context_len - valid.numel(),), generator=gen)
            valid = torch.cat([valid, valid[extra_pos.to(valid.device)]])
        idx_rows.append(valid)

    idx = torch.stack(idx_rows, dim=0)  # (B, max_context_len)
    gather_idx = idx.unsqueeze(-1)      # (B, max_context_len, 1)

    out = {
        "series_c": series_c.gather(1, gather_idx),
        "coords_c": grid.gather(1, gather_idx),
    }
    if covariates is not None:
        cov_idx = idx[:, None, :, None].expand(-1, covariates.shape[1], -1, 1)
        out["covar_c"] = covariates.gather(2, cov_idx)

    return out

