from typing import Sequence, Tuple
from warnings import warn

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
    raise ValueError(
        f"Unsupported {name} type {type(x)}, expected `torch.Tensor`, `np.ndarray`, or `pd.DataFrame`."
    )


def _stack_if_uniform(tensors: list[torch.Tensor]) -> torch.Tensor | list[torch.Tensor]:
    """Stack a list of tensors along dim 0 if all share the exact same shape; otherwise keep as list."""
    if all(t.shape == tensors[0].shape for t in tensors):
        return torch.stack(tensors, dim=0)
    return tensors


def _check_input_dim(
    x: torch.Tensor,
    has_batch_dim: bool = True,
) -> Tuple[torch.Tensor, int]:
    """Validate a target tensor and reshape it to `(bs * num_var, T, 1)` (channel independence).

    Checks that `x` is numeric, non-empty, 1D-3D, contains no `±inf`, and has at least one
    non-NaN observation per series. Returns `(reshaped_tensor, num_var)`.
    """
    x = _to_float_tensor(x, name="input")

    if x.ndim == 0 or x.numel() == 0:
        raise ValueError(
            f"Input tensor of shape {tuple(x.shape)} must be non-empty and at least 1D."
        )

    if x.ndim == 1:
        x = x.unsqueeze(0).unsqueeze(-1)  # (1, T, 1)
    elif x.ndim == 2:
        x = x.unsqueeze(-1 if has_batch_dim else 0)  # (B, T, 1) or (1, T, C)

    if x.ndim != 3:
        raise ValueError(f"Expected 1D-3D tensor, got {x.ndim}D tensor of shape {tuple(x.shape)}.")

    if torch.isinf(x).any():
        raise ValueError("Input tensor contains infinite values (inf / -inf).")

    # Channel independence: fold target variates into the batch dimension.
    num_var = x.shape[-1]
    if num_var > 1:
        x = rearrange(x, "b t c -> (b c) t 1")

    if x.isnan().all(dim=1).any():
        raise ValueError(
            f"Input tensor of shape {x.shape} contains at least one sample full of NaNs, stop here"
        )

    return x, num_var


def _extract_dict_targets(list_inputs: list[dict]) -> torch.Tensor | list[torch.Tensor]:
    """Extract and convert the `'target'` array from each dict sample, stacking if shapes match."""
    if not all(isinstance(d, dict) and "target" in d for d in list_inputs):
        keys = list(list_inputs[0].keys()) if isinstance(list_inputs[0], dict) else type(list_inputs[0])
        raise ValueError(f"All dict inputs must have a 'target' key, received {keys} instead.")
    tensors = [_to_float_tensor(d["target"], name="target") for d in list_inputs]
    return _stack_if_uniform(tensors)


def _extract_dict_covariates(
    list_inputs: list[dict],
    key: str,
    selected_keys: list[str] | None = None,
) -> Tuple[torch.Tensor | list[torch.Tensor] | None, list[str]]:
    """Extract a covariate dict field (`'past_covariates'` or `'future_covariates'`) across samples.

    Validates identical keys across samples, ensures each covariate is non-empty and 1D,
    stacks channels into `(C, T, 1)` per sample (or `(B, C, T, 1)` when lengths match),
    and returns `(covars_or_None, used_keys)`.
    """
    if not all(isinstance(d, dict) and key in d for d in list_inputs):
        raise ValueError(f"All dict samples must contain the '{key}' key.")
    if not all(isinstance(d[key], dict) for d in list_inputs):
        raise ValueError(f"Expected '{key}' values to be dicts for all samples.")

    first_keys = list(list_inputs[0][key].keys())
    if len(first_keys) == 0:
        if any(len(d[key]) > 0 for d in list_inputs):
            raise ValueError("Expected all samples in `covars` dicts to have identical covariate keys.")
        return None, selected_keys or []

    keys = list(selected_keys) if selected_keys else first_keys
    if not all(all(k in d[key] for k in keys) and len(d[key]) == len(keys) for d in list_inputs):
        raise ValueError("Expected all samples in `covars` dicts to have identical covariate keys.")

    samples = []
    for d in list_inputs:
        cov_tensors = []
        for k in keys:
            t = _to_float_tensor(d[key][k], name=f"{key}['{k}']")
            if t.numel() == 0 or not (t.ndim == 1 or (t.ndim == 2 and 1 in t.shape)):
                raise ValueError("Expected covariates in a dict to be non-empty 1D Tensors.")
            cov_tensors.append(t.reshape(-1))
        try:
            samples.append(torch.stack(cov_tensors, dim=0).unsqueeze(-1))  # (C, T, 1)
        except Exception as err:
            raise ValueError(
                "For a given sample, all covariates should be aligned and of the same length. "
                "Check `covars` arg."
            ) from err

    return _stack_if_uniform(samples), keys


def _parse_dict_covariates(
    covars: list[dict],
    expected_past_lengths: Sequence[int] | None = None,
    expected_future_length: int | None = None,
) -> torch.Tensor | list[torch.Tensor] | None:
    """Parse and concatenate `'past_covariates'` and optional `'future_covariates'` from dict inputs.

    Preserves all historical covariate channels in the key order of `past_covariates`.
    When `future_covariates` provides only a subset of those channels (mixed past-only +
    known-future), missing future channels are padded with `NaN`s over the horizon.
    Validates past/future lengths independently before concatenation and handles mixed
    Tensor/list shapes (e.g. irregular history lengths paired with a uniform horizon).
    """
    if "past_covariates" not in covars[0]:
        warn("no past covariates provided, skip all covariates for forecast")
        return None

    past_covars, past_keys = _extract_dict_covariates(covars, key="past_covariates")
    if past_covars is None:
        return None

    has_future = any("future_covariates" in d for d in covars)
    if has_future and not all("future_covariates" in d for d in covars):
        raise ValueError(
            "Inconsistent covariate keys across `inputs` dicts: "
            "some samples provide 'future_covariates' and others do not."
        )

    future_covars = None
    if has_future:
        if not all(isinstance(d["future_covariates"], dict) for d in covars):
            raise ValueError("Expected 'future_covariates' values to be dicts for all samples.")
        if any(len(d["future_covariates"]) > 0 for d in covars):
            if not all(len(d["future_covariates"]) > 0 for d in covars):
                raise ValueError("Expected all samples in `covars` dicts to have identical covariate keys.")
            past_key_set = set(past_keys)
            aligned_covars = []
            for sample in covars:
                future = sample["future_covariates"]
                if not set(future).issubset(past_key_set):
                    raise ValueError(
                        "Future covariate names must be a subset of historical covariate names."
                    )
                first_future = _to_float_tensor(next(iter(future.values())), name="future_covariates")
                if first_future.numel() == 0 or not (
                    first_future.ndim == 1 or (first_future.ndim == 2 and 1 in first_future.shape)
                ):
                    raise ValueError("Expected covariates in a dict to be non-empty 1D Tensors.")
                horizon = first_future.numel()
                aligned_future = {
                    name: future[name] if name in future else torch.full((horizon,), torch.nan)
                    for name in past_keys
                }
                aligned_covars.append({**sample, "future_covariates": aligned_future})
            future_covars, _ = _extract_dict_covariates(
                aligned_covars, key="future_covariates", selected_keys=past_keys
            )

    if expected_past_lengths is not None:
        past_lens = (
            [past_covars.shape[-2]] * len(past_covars)
            if isinstance(past_covars, torch.Tensor)
            else [x.shape[-2] for x in past_covars]
        )
        if len(past_lens) != len(expected_past_lengths):
            raise ValueError(
                f"Number of covariate samples ({len(past_lens)}) does not match "
                f"number of target samples ({len(expected_past_lengths)})."
            )
        for idx, (p_len, exp_len) in enumerate(zip(past_lens, expected_past_lengths)):
            if p_len != exp_len:
                raise ValueError(
                    f"Past covariate length {p_len} does not match target context length {exp_len} for sample {idx}."
                )

    if expected_future_length is not None and future_covars is not None:
        future_lens = (
            [future_covars.shape[-2]] * len(future_covars)
            if isinstance(future_covars, torch.Tensor)
            else [x.shape[-2] for x in future_covars]
        )
        for idx, f_len in enumerate(future_lens):
            if f_len != expected_future_length:
                raise ValueError(
                    f"Future covariate length {f_len} does not match prediction_length {expected_future_length} for sample {idx}."
                )

    if future_covars is None:
        return past_covars

    if isinstance(past_covars, torch.Tensor) and isinstance(future_covars, torch.Tensor):
        return torch.cat([past_covars, future_covars], dim=-2)  # (B, C, T_past + T_fut, 1)

    return [torch.cat([x_c, x_t], dim=-2) for x_c, x_t in zip(past_covars, future_covars)]


def _standardize_covar_tensor(covars: torch.Tensor) -> torch.Tensor:
    """Validate a batched covariate tensor (non-empty, finite, 1D-4D) and reshape to `(B, C, T, 1)`."""
    if covars.ndim == 0 or covars.numel() == 0:
        raise ValueError(
            f"Covariate tensor of shape {tuple(covars.shape)} must be non-empty and 1D-4D."
        )
    if torch.isinf(covars).any():
        raise ValueError("Covariate tensor contains infinite values (inf / -inf).")

    if covars.ndim == 1:
        return rearrange(covars, "t -> 1 1 t 1")
    if covars.ndim == 2:
        return rearrange(covars, "b t -> b 1 t 1")
    if covars.ndim == 3:
        return rearrange(covars, "b t c -> b c t 1")
    if covars.ndim == 4 and covars.shape[-1] == 1:
        return covars
    raise ValueError(
        f"Expected 1D-4D covariate tensor (with last dim 1 if 4D), got shape {tuple(covars.shape)}."
    )


def _standardize_covar_list(covars: list[torch.Tensor]) -> list[torch.Tensor]:
    """Validate each variable-length covariate tensor (1D-3D, finite, uniform channel count) as `(1, C, T_i, 1)`."""
    standardized = []
    for x in covars:
        if x.ndim == 0 or x.numel() == 0:
            raise ValueError(
                f"Covariate tensor of shape {tuple(x.shape)} must be non-empty and 1D-3D."
            )
        if torch.isinf(x).any():
            raise ValueError("Covariate tensor contains infinite values (inf / -inf).")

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
        raise ValueError(
            f"All elements in `covars` list must have the same number of covariates, received {num_covs}."
        )
    return standardized


def validate_target_inputs(
    inputs: list | torch.Tensor | np.ndarray | pd.DataFrame,
) -> Tuple[list[torch.Tensor] | torch.Tensor, int]:
    """Validate and standardize target inputs into `(bs * C, T, 1)` or `list[(C, T_i, 1)]`.

    Accepts a Tensor, NumPy array, DataFrame, or non-empty list of arrays/DataFrames/dicts.
    Enforces uniform `num_variates` across list elements.
    Returns `(standardized_inputs, num_var)`.
    """
    if isinstance(inputs, list):
        if len(inputs) == 0:
            raise ValueError("`inputs` list must not be empty.")
        if any(isinstance(x, dict) for x in inputs):
            if not all(isinstance(x, dict) for x in inputs):
                raise ValueError("Cannot mix dict and non-dict elements in `inputs`.")
            out = _extract_dict_targets(inputs)
        else:
            out = _stack_if_uniform([_to_float_tensor(x, name="inputs") for x in inputs])
    elif isinstance(inputs, pd.DataFrame):
        out = _to_float_tensor(inputs, name="inputs").unsqueeze(-1)  # (B, T, 1)
    elif isinstance(inputs, (np.ndarray, torch.Tensor)):
        out = _to_float_tensor(inputs, name="inputs")
    else:
        raise ValueError(
            f"input type {type(inputs)} not supported, should be one of `torch.Tensor`, `np.ndarray`, `pd.DataFrame` or a `list`"
        )

    if isinstance(out, torch.Tensor):
        out, num_var = _check_input_dim(out, has_batch_dim=True)
        return out, num_var

    checked = [_check_input_dim(x, has_batch_dim=False) for x in out]
    num_vars = [x[1] for x in checked]
    if len(set(num_vars)) != 1:
        raise ValueError(
            f"All elements in `inputs` list must have the same number of variates, received {num_vars}."
        )
    tensors = [x[0] for x in checked]
    return tensors, num_vars[0]


def validate_covar_inputs(
    covars: list | torch.Tensor | np.ndarray | None,
    expected_past_lengths: Sequence[int] | None = None,
    expected_future_length: int | None = None,
) -> list[torch.Tensor] | torch.Tensor | None:
    """Validate and standardize covariates into `(bs, C, T, 1)`, `list[(1, C, T_i, 1)]`, or `None`.

    Accepts `None`, a Tensor/NumPy array, or a non-empty list of arrays/DataFrames/dicts.
    """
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
            parsed = [_to_float_tensor(x, name="covars") for x in covars]

        if isinstance(parsed, list):
            parsed = _stack_if_uniform(parsed)
    else:
        raise ValueError(f"Unsupported type {type(covars)}")

    if isinstance(parsed, torch.Tensor):
        return _standardize_covar_tensor(parsed)
    return _standardize_covar_list(parsed)


def adapt_inputs(
    inputs,
    covars: list | torch.Tensor | np.ndarray | None = None,
    prediction_length: int | None = None,
) -> Tuple[
    list[torch.Tensor] | torch.Tensor,
    list[torch.Tensor] | torch.Tensor | None,
    int,
]:
    """Preprocess raw target and covariate inputs into standardized TS-ICL tensors.

    Extracts covariates embedded in dict inputs (rejecting conflicts with `covars`),
    validates targets and covariates independently, broadcasts covariates across target
    variates in multivariate settings, and verifies batch/alignment consistency.

    Returns `(std_inputs, std_covars, num_var)`.
    """
    if isinstance(inputs, list) and len(inputs) > 0 and all(isinstance(d, dict) for d in inputs):
        has_covar_keys = any(
            k in d for d in inputs for k in ("past_covariates", "future_covariates")
        )
        if has_covar_keys:
            if covars is not None:
                raise ValueError(
                    "Covariates were provided both in `inputs` dicts and via the `covars` argument."
                )
            if any("past_covariates" in d for d in inputs) and not all("past_covariates" in d for d in inputs):
                raise ValueError(
                    "Inconsistent covariate keys across `inputs` dicts: "
                    "some samples provide 'past_covariates' and others do not."
                )
            covars = [{k: v for k, v in x.items() if k != "target"} for x in inputs]

    std_inputs, num_var = validate_target_inputs(inputs)

    expected_past_lengths = (
        [std_inputs.shape[1]] * (len(std_inputs) // num_var)
        if isinstance(std_inputs, torch.Tensor)
        else [x.shape[1] for x in std_inputs]
    )
    std_covars = validate_covar_inputs(
        covars,
        expected_past_lengths=expected_past_lengths,
        expected_future_length=prediction_length,
    )

    if std_covars is not None:
        if isinstance(std_covars, torch.Tensor) != isinstance(std_inputs, torch.Tensor):
            raise ValueError(
                "Inconsistent alignment between `inputs` and `covars` "
                "(one has uniform sequence lengths and the other does not)."
            )

        if isinstance(std_covars, torch.Tensor) and len(std_covars) != len(std_inputs):
            if len(std_covars) * num_var != len(std_inputs):
                raise ValueError(
                    f"Incompatible batch sizes between covars ({std_covars.shape}) and inputs ({std_inputs.shape})." # pyright: ignore[reportAttributeAccessIssue]
                )
            std_covars = repeat(std_covars, "n c t 1 -> (n b) c t 1", b=num_var)

        elif isinstance(std_covars, list):
            if len(std_covars) != len(std_inputs):
                raise ValueError(
                    f"Number of covariate samples ({len(std_covars)}) does not match "
                    f"number of target samples ({len(std_inputs)})."
                )
            if len(std_covars[0]) != len(std_inputs[0]):
                if not all(len(x) == 1 for x in std_covars):
                    raise ValueError("Incompatible covariate and target batch dimensions in list inputs.")
                std_covars = [repeat(x, "1 c t 1 -> b c t 1", b=len(y)) for x, y in zip(std_covars, std_inputs)]

        if len(std_covars) != len(std_inputs):
            raise ValueError(
                f"Number of covariate samples ({len(std_covars)}) does not match "
                f"number of target samples ({len(std_inputs)})."
            )

    return std_inputs, std_covars, num_var
