"""Convert public inputs to target rows (B*V, T, 1) and aligned covariates (B*V, C, T, 1).

Each target variable is predicted independently. Unequal lengths stay in a list
until the pipeline groups samples that can share a batch without padding.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch


def _to_float_tensor(x, name: str = "input") -> torch.Tensor:
    """Convert a numeric Tensor, NumPy array, or DataFrame to a float32 `torch.Tensor`.

    Rejects booleans, non-numeric dtypes, and unsupported container types with `ValueError`.
    """
    if isinstance(x, pd.DataFrame):
        x = x.values
    if isinstance(x, np.ndarray):
        if x.dtype == np.bool_ or not np.issubdtype(x.dtype, np.number):
            raise ValueError(f"Expected numeric {name}, got numpy dtype {x.dtype}.")
        return torch.as_tensor(x, dtype=torch.float32)
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.bool or not (x.is_floating_point() or x.is_signed() or x.dtype == torch.uint8):
            raise ValueError(f"Expected numeric {name}, got torch dtype {x.dtype}.")
        return x.to(dtype=torch.float32)
    raise ValueError(f"Unsupported {name} type {type(x)}, expected `torch.Tensor`, `np.ndarray`, or `pd.DataFrame`.")


def _to_1d_covar(x, name: str) -> torch.Tensor:
    """Convert a dict covariate value to a non-empty 1D float32 tensor."""
    t = _to_float_tensor(x, name=name)
    if t.numel() == 0 or not (t.ndim == 1 or (t.ndim == 2 and 1 in t.shape)):
        raise ValueError("Expected covariates in a dict to be non-empty 1D Tensors.")
    return t.reshape(-1)


def _validate_nonempty_finite(x: torch.Tensor, name: str) -> None:
    """Ensure a tensor is non-empty, at least 1D, and contains no `±inf`."""
    if x.ndim == 0 or x.numel() == 0:
        raise ValueError(f"{name} tensor of shape {tuple(x.shape)} must be non-empty and at least 1D.")
    if torch.isinf(x).any():
        raise ValueError(f"{name} tensor contains infinite values (inf / -inf).")


def _stack_if_uniform(tensors: list[torch.Tensor]) -> torch.Tensor | list[torch.Tensor]:
    """Stack a list of tensors along dim 0 if all share the exact same shape; otherwise keep as list."""
    if all(t.shape == tensors[0].shape for t in tensors):
        return torch.stack(tensors, dim=0)
    return tensors


def _seq_lengths(x: torch.Tensor | list[torch.Tensor], dim: int) -> list[int]:
    """Return per-sample sequence lengths along `dim` for a stacked tensor or ragged list."""
    return [x.shape[dim]] * len(x) if isinstance(x, torch.Tensor) else [t.shape[dim] for t in x]


def _check_input_dim(x: torch.Tensor, has_batch_dim: bool = True) -> tuple[torch.Tensor, int]:
    """Validate a float32 target tensor and reshape it to `(bs * num_var, T, 1)` (channel independence)."""
    _validate_nonempty_finite(x, name="Input")

    if x.ndim == 1:
        x = x.unsqueeze(0).unsqueeze(-1)  # (1, T, 1)
    elif x.ndim == 2:
        x = x.unsqueeze(-1 if has_batch_dim else 0)  # (B, T, 1) or (1, T, C)

    if x.ndim != 3:
        raise ValueError(f"Expected 1D-3D tensor, got {x.ndim}D tensor of shape {tuple(x.shape)}.")

    num_var = x.shape[-1]
    if num_var > 1:
        x = x.transpose(1, 2).reshape(-1, x.shape[1], 1)

    if x.isnan().all(dim=1).any():
        raise ValueError(f"Input tensor of shape {x.shape} contains at least one sample full of NaNs, stop here")

    return x, num_var


def _extract_dict_targets(list_inputs: list[dict]) -> torch.Tensor | list[torch.Tensor]:
    """Extract and convert the `'target'` array from each dict sample, stacking if shapes match."""
    if not all("target" in d for d in list_inputs):
        raise ValueError(f"All dict inputs must have a 'target' key, received {list(list_inputs[0].keys())} instead.")
    return _stack_if_uniform([_to_float_tensor(d["target"], name="target") for d in list_inputs])


def _parse_dict_covariates(
    covars: list[dict],
    expected_past_lengths: Sequence[int] | None = None,
    expected_future_length: int | None = None,
) -> torch.Tensor | list[torch.Tensor] | None:
    """Align channel names across both segments. Missing observations stay NaN."""
    if expected_past_lengths is not None and len(covars) != len(expected_past_lengths):
        raise ValueError("Number of covariate samples does not match number of target samples.")

    def dictionaries(key):
        rows = [sample.get(key, {}) for sample in covars]
        if not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"Expected '{key}' values to be dicts for all samples.")
        return [{k: _to_1d_covar(v, f"{key}[{k!r}]") for k, v in row.items()} for row in rows]

    past = dictionaries("past_covariates")
    future = dictionaries("future_covariates")
    keys = list(dict.fromkeys(k for row in past + future for k in row))
    if not keys:
        return None
    prototype = next(v for row in past + future for v in row.values())
    horizon = next((v.numel() for row in future for v in row.values()), 0)
    if horizon and expected_future_length is not None and horizon != expected_future_length:
        raise ValueError("Future covariate length does not match prediction_length.")

    samples = []
    for i, (history, known) in enumerate(zip(past, future, strict=True)):
        if expected_past_lengths is None and not history:
            raise ValueError("Future-only covariates require a target context length.")
        length = expected_past_lengths[i] if expected_past_lengths is not None else next(iter(history.values())).numel()
        if any(v.numel() != length for v in history.values()):
            raise ValueError(f"Past covariate length does not match target context length for sample {i}.")
        if any(v.numel() != horizon for v in known.values()):
            raise ValueError(f"Future covariate length does not match prediction_length for sample {i}.")
        values = prototype.new_full((len(keys), length + horizon, 1), torch.nan)
        for j, key in enumerate(keys):
            if key in history:
                values[j, :length, 0] = history[key]
            if key in known:
                values[j, length:, 0] = known[key]
        samples.append(values)
    return _stack_if_uniform(samples)


def _standardize_covar_tensor(covars: torch.Tensor) -> torch.Tensor:
    """Validate a batched covariate tensor (non-empty, finite, 1D-4D) and reshape to `(B, C, T, 1)`."""
    _validate_nonempty_finite(covars, name="Covariate")

    if covars.ndim == 1:
        return covars[None, None, :, None]
    if covars.ndim == 2:
        return covars[:, None, :, None]
    if covars.ndim == 3:
        return covars.transpose(1, 2).unsqueeze(-1)
    if covars.ndim == 4 and covars.shape[-1] == 1:
        return covars
    raise ValueError(f"Expected 1D-4D covariate tensor (with last dim 1 if 4D), got shape {tuple(covars.shape)}.")


def _standardize_covar_list(covars: list[torch.Tensor]) -> list[torch.Tensor]:
    """Validate each variable-length covariate tensor (1D-3D, finite, uniform channel count) as `(1, C, T_i, 1)`."""
    standardized = []
    for x in covars:
        _validate_nonempty_finite(x, name="Covariate")
        if x.ndim == 1:
            standardized.append(x[None, None, :, None])
        elif x.ndim == 2:
            standardized.append(x.transpose(0, 1)[None, :, :, None])
        elif x.ndim == 3 and x.shape[-1] == 1:
            standardized.append(x.unsqueeze(0))
        else:
            raise ValueError(
                f"Expected 1D-3D covariate tensor in list (with last dim 1 if 3D), got shape {tuple(x.shape)}."
            )

    num_covs = [x.shape[1] for x in standardized]
    if len(set(num_covs)) != 1:
        raise ValueError(f"All elements in `covars` list must have the same number of covariates, received {num_covs}.")
    return standardized


def validate_target_inputs(
    inputs: list | torch.Tensor | np.ndarray | pd.DataFrame,
) -> tuple[list[torch.Tensor] | torch.Tensor, int]:
    """Validate and standardize target inputs into `(bs * C, T, 1)` or `list[(C, T_i, 1)]`."""
    if isinstance(inputs, list):
        if len(inputs) == 0:
            raise ValueError("`inputs` list must not be empty.")
        if any(isinstance(x, dict) for x in inputs):
            if not all(isinstance(x, dict) for x in inputs):
                raise ValueError("Cannot mix dict and non-dict elements in `inputs`.")
            out = _extract_dict_targets(inputs)
        else:
            out = _stack_if_uniform([_to_float_tensor(x, name="inputs") for x in inputs])
    else:
        out = _to_float_tensor(inputs, name="inputs")

    if isinstance(out, torch.Tensor):
        return _check_input_dim(out, has_batch_dim=True)

    checked = [_check_input_dim(x, has_batch_dim=False) for x in out]
    num_vars = [x[1] for x in checked]
    if len(set(num_vars)) != 1:
        raise ValueError(f"All elements in `inputs` list must have the same number of variates, received {num_vars}.")
    return [x[0] for x in checked], num_vars[0]


def validate_covar_inputs(
    covars: list | torch.Tensor | np.ndarray | None,
    expected_past_lengths: Sequence[int] | None = None,
    expected_future_length: int | None = None,
) -> list[torch.Tensor] | torch.Tensor | None:
    """Validate and standardize covariates into `(bs, C, T, 1)`, `list[(1, C, T_i, 1)]`, or `None`."""
    if covars is None:
        return None

    if isinstance(covars, (np.ndarray, torch.Tensor)):
        parsed: torch.Tensor | list[torch.Tensor] | None = _to_float_tensor(covars, name="covars")
    elif isinstance(covars, list):
        if len(covars) == 0:
            raise ValueError("`covars` list must not be empty.")
        if any(isinstance(x, dict) for x in covars):
            if not all(isinstance(x, dict) for x in covars):
                raise ValueError("Cannot mix dict and non-dict elements in `covars`.")
            parsed = _parse_dict_covariates(
                covars,
                expected_past_lengths=expected_past_lengths,
                expected_future_length=expected_future_length,
            )
            if parsed is None:
                return None
        else:
            parsed = _stack_if_uniform([_to_float_tensor(x, name="covars") for x in covars])
    else:
        raise ValueError(f"Unsupported type {type(covars)}")

    if isinstance(parsed, torch.Tensor):
        return _standardize_covar_tensor(parsed)
    return _standardize_covar_list(parsed)


def _parse_dict_static_covariates(samples: list[dict]) -> torch.Tensor | None:
    """Align optional `'static_covariates'` dicts or 1D vectors across samples into `(B, S)`."""
    raw = [sample.get("static_covariates") for sample in samples]
    if all(v is None for v in raw):
        return None
    if any(isinstance(v, dict) for v in raw):
        if not all(v is None or isinstance(v, dict) for v in raw):
            raise ValueError("Cannot mix dict and non-dict 'static_covariates' across samples.")
        rows = [
            {k: _to_float_tensor(torch.as_tensor(val), name=f"static_covariates[{k!r}]").reshape(-1) for k, val in (row or {}).items()}
            for row in raw
        ]
        for row in rows:
            if any(v.numel() != 1 for v in row.values()):
                raise ValueError("Expected scalar values in 'static_covariates' dicts.")
        keys = list(dict.fromkeys(k for row in rows for k in row))
        if not keys:
            return None
        out = torch.full((len(samples), len(keys)), torch.nan, dtype=torch.float32)
        for i, row in enumerate(rows):
            for j, key in enumerate(keys):
                if key in row:
                    out[i, j] = row[key].item()
        return out
    vecs = [
        None if v is None else _to_float_tensor(v, name="static_covariates").reshape(-1)
        for v in raw
    ]
    first = next(v for v in vecs if v is not None)
    if any(v is not None and v.numel() != first.numel() for v in vecs):
        raise ValueError("All 'static_covariates' vectors must share the same feature count.")
    out = first.new_full((len(samples), first.numel()), torch.nan)
    for i, v in enumerate(vecs):
        if v is not None:
            out[i] = v
    return out


def validate_static_inputs(
    static_covars: list | torch.Tensor | np.ndarray | None,
    num_samples: int,
    num_var: int,
    *,
    is_ragged: bool,
) -> torch.Tensor | list[torch.Tensor] | None:
    """Validate optional static covariates into `(B*V, S)` or `list[(V, S)]`."""
    if static_covars is None:
        return None
    if isinstance(static_covars, list):
        if len(static_covars) == 0:
            raise ValueError("`static_covars` list must not be empty.")
        if any(isinstance(x, dict) for x in static_covars):
            if not all(isinstance(x, dict) for x in static_covars):
                raise ValueError("Cannot mix dict and non-dict elements in `static_covars`.")
            parsed = _parse_dict_static_covariates(static_covars)
            if parsed is None:
                return None
        else:
            rows = [_to_float_tensor(x, name="static_covars").reshape(-1) for x in static_covars]
            if len({r.numel() for r in rows}) != 1:
                raise ValueError("All elements in `static_covars` list must share the same feature count.")
            parsed = torch.stack(rows, dim=0)
    else:
        parsed = _to_float_tensor(static_covars, name="static_covars")
        if parsed.ndim == 1:
            parsed = parsed.unsqueeze(0)
        elif parsed.ndim == 3 and parsed.shape[-1] == 1:
            parsed = parsed.squeeze(-1)
        elif parsed.ndim != 2:
            raise ValueError(f"Expected 1D-2D static covariate tensor, got shape {tuple(parsed.shape)}.")
    _validate_nonempty_finite(parsed, name="Static covariate")
    if is_ragged:
        if len(parsed) != num_samples:
            raise ValueError("Number of static covariate samples does not match number of target samples.")
        return [parsed[i : i + 1].repeat(num_var, 1) for i in range(num_samples)]
    if len(parsed) == num_samples:
        return parsed.repeat_interleave(num_var, dim=0) if num_var > 1 else parsed
    if len(parsed) == num_samples * num_var:
        return parsed
    raise ValueError(
        f"Incompatible batch sizes between static_covars ({parsed.shape}) and inputs ({num_samples} x {num_var})."
    )


def augment_cross_variate_covariates(
    series: torch.Tensor | list[torch.Tensor],
    covars: torch.Tensor | list[torch.Tensor] | None,
    num_var: int,
    horizon: int,
) -> torch.Tensor | list[torch.Tensor] | None:
    """Append the other `V - 1` target histories as past-only covariates for each target variate."""
    if num_var <= 1:
        return covars

    def augment_block(x: torch.Tensor, c: torch.Tensor | None) -> torch.Tensor:
        # x: (B * V, T, 1), c: (B * V, C, T or T + H, 1) or None.
        bv, t_len, _ = x.shape
        b = bv // num_var
        xv = x.view(b, num_var, t_len, 1)
        peers = torch.stack(
            [
                torch.cat((xv[:, :v], xv[:, v + 1 :]), dim=1)
                for v in range(num_var)
            ],
            dim=1,
        ).reshape(bv, num_var - 1, t_len, 1)
        if c is None:
            return peers
        if c.shape[2] > t_len:
            pad = peers.new_full((bv, num_var - 1, c.shape[2] - t_len, 1), torch.nan)
            peers = torch.cat((peers, pad), dim=2)
        return torch.cat((c, peers), dim=1)

    if isinstance(series, torch.Tensor):
        assert covars is None or isinstance(covars, torch.Tensor)
        return augment_block(series, covars)
    return [
        augment_block(x, None if covars is None else covars[i])
        for i, x in enumerate(series)
    ]


def adapt_inputs(
    inputs,
    covars: list | torch.Tensor | np.ndarray | None = None,
    prediction_length: int | None = None,
    *,
    static_covars: list | torch.Tensor | np.ndarray | None = None,
    return_static: bool = False,
):
    """Preprocess raw target and covariate inputs into standardized TS-ICL tensors.

    Returns `(std_inputs, std_covars, num_var)`, or `(std_inputs, std_covars, std_static, num_var)`
    when `return_static=True`.
    """
    if isinstance(inputs, list) and inputs and all(isinstance(d, dict) for d in inputs):
        if any(k in d for d in inputs for k in ("past_covariates", "future_covariates")):
            if covars is not None:
                raise ValueError("Covariates were provided both in `inputs` dicts and via the `covars` argument.")
            covars = inputs
        if any("static_covariates" in d for d in inputs):
            if static_covars is not None:
                raise ValueError("Static covariates were provided both in `inputs` dicts and via `static_covars`.")
            static_covars = inputs

    std_inputs, num_var = validate_target_inputs(inputs)

    expected_past_lengths = (
        [std_inputs.shape[1]] * (len(std_inputs) // num_var)
        if isinstance(std_inputs, torch.Tensor)
        else _seq_lengths(std_inputs, dim=1)
    )
    std_covars = validate_covar_inputs(
        covars,
        expected_past_lengths=expected_past_lengths,
        expected_future_length=prediction_length,
    )
    std_static = validate_static_inputs(
        static_covars,
        num_samples=len(expected_past_lengths),
        num_var=num_var,
        is_ragged=isinstance(std_inputs, list),
    )

    if std_covars is None:
        if return_static:
            return std_inputs, None, std_static, num_var
        return std_inputs, None, num_var

    if isinstance(std_inputs, torch.Tensor) and isinstance(std_covars, torch.Tensor):
        # Callers may supply one row per target or share a row across its variables.
        if len(std_covars) != len(std_inputs):
            if len(std_covars) * num_var != len(std_inputs):
                raise ValueError(
                    f"Incompatible batch sizes between covars ({std_covars.shape}) and inputs ({std_inputs.shape})."
                )
            std_covars = std_covars.repeat_interleave(num_var, dim=0)
    elif isinstance(std_inputs, list) and isinstance(std_covars, list):
        if len(std_covars) != len(std_inputs):
            raise ValueError("Number of covariate samples does not match number of target samples.")
        if num_var > 1:
            std_covars = [x.repeat(num_var, 1, 1, 1) for x in std_covars]
    else:
        raise ValueError("Inconsistent alignment between inputs and covars: only one has uniform lengths.")

    if return_static:
        return std_inputs, std_covars, std_static, num_var
    return std_inputs, std_covars, num_var
