"""Convert public inputs to target rows (B*V, T, 1) and aligned covariates (B*V, C, T, 1).

Each target variable is predicted independently. Unequal lengths stay in a list
until the pipeline groups samples that can share a batch without padding.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from einops import rearrange, repeat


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
        x = rearrange(x, "b t c -> (b c) t 1")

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
        return rearrange(covars, "t -> 1 1 t 1")
    if covars.ndim == 2:
        return rearrange(covars, "b t -> b 1 t 1")
    if covars.ndim == 3:
        return rearrange(covars, "b t c -> b c t 1")
    if covars.ndim == 4 and covars.shape[-1] == 1:
        return covars
    raise ValueError(f"Expected 1D-4D covariate tensor (with last dim 1 if 4D), got shape {tuple(covars.shape)}.")


def _standardize_covar_list(covars: list[torch.Tensor]) -> list[torch.Tensor]:
    """Validate each variable-length covariate tensor (1D-3D, finite, uniform channel count) as `(1, C, T_i, 1)`."""
    standardized = []
    for x in covars:
        _validate_nonempty_finite(x, name="Covariate")
        if x.ndim == 1:
            standardized.append(rearrange(x, "t -> 1 1 t 1"))
        elif x.ndim == 2:
            standardized.append(rearrange(x, "t c -> 1 c t 1"))
        elif x.ndim == 3 and x.shape[-1] == 1:
            standardized.append(rearrange(x, "c t 1 -> 1 c t 1"))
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


def adapt_inputs(
    inputs,
    covars: list | torch.Tensor | np.ndarray | None = None,
    prediction_length: int | None = None,
) -> tuple[
    list[torch.Tensor] | torch.Tensor,
    list[torch.Tensor] | torch.Tensor | None,
    int,
]:
    """Preprocess raw target and covariate inputs into standardized TS-ICL tensors.

    Returns `(std_inputs, std_covars, num_var)`.
    """
    if isinstance(inputs, list) and inputs and all(isinstance(d, dict) for d in inputs):
        if any(k in d for d in inputs for k in ("past_covariates", "future_covariates")):
            if covars is not None:
                raise ValueError("Covariates were provided both in `inputs` dicts and via the `covars` argument.")
            covars = inputs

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

    if std_covars is None:
        return std_inputs, None, num_var

    if isinstance(std_inputs, torch.Tensor) and isinstance(std_covars, torch.Tensor):
        # Callers may supply one row per target or share a row across its variables.
        if len(std_covars) != len(std_inputs):
            if len(std_covars) * num_var != len(std_inputs):
                raise ValueError(
                    f"Incompatible batch sizes between covars ({std_covars.shape}) and inputs ({std_inputs.shape})."
                )
            std_covars = repeat(std_covars, "n c t 1 -> (n b) c t 1", b=num_var)
    elif isinstance(std_inputs, list) and isinstance(std_covars, list):
        if len(std_covars) != len(std_inputs):
            raise ValueError("Number of covariate samples does not match number of target samples.")
        if num_var > 1:
            std_covars = [repeat(x, "1 c t 1 -> b c t 1", b=num_var) for x in std_covars]
    else:
        raise ValueError("Inconsistent alignment between inputs and covars: only one has uniform lengths.")

    return std_inputs, std_covars, num_var
