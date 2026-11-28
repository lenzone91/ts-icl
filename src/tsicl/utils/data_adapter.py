from typing import Sequence, Tuple
from warnings import warn

import numpy as np
import pandas as pd
import torch
from einops import rearrange


def _to_float_tensor(x, name: str = "input") -> torch.Tensor:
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


def validate_target_inputs(
    inputs: list | torch.Tensor | np.ndarray | pd.DataFrame,
    batch_size: int
) -> Tuple[int, bool, int, list | torch.Tensor]:
    """Check dims and standardize all target tensor shapes.

    Ignore covariates.

    Returns
    -------
    num_batches : int
        The total number of mini batches to process.
    
    is_tensor : bool
        Whether the returned inputs are torch Tensor.
    
    num_var : int
        Number of target variables now hidden in batch dimension.
    
    out : torch.Tensor or list
        Preprocessed inputs as Tensors of shape `(batch, seq_len, 1)`.
        If multiple variables to predict, all are stacked in the batch dimension.
    """

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"Arg `batch_size` must be a positive int, received {batch_size!r} instead.")
    
    # convert list of tensors to stacked tensor, whenever possible:
    if isinstance(inputs, list):

        if len(inputs) == 0:
            raise ValueError("`inputs` list must not be empty.")

        # for fevbench
        if any(isinstance(x, dict) for x in inputs):
            if not all(isinstance(x, dict) for x in inputs):
                raise ValueError("Cannot mix dict and non-dict elements in `inputs`.")
            if 'target' not in inputs[0].keys():
                raise ValueError(
                    f"Dict input should have a 'target' key, received keys {list(inputs[0].keys())} instead"
                )
            out, _ = _list_dict_inputs_utils(inputs, key = 'target', _future_cov_keys = []) # Tensor or list[Tensor]
        else:
            out = [_to_float_tensor(x, name="inputs") for x in inputs]

        # for time
        if isinstance(out, list) and isinstance(out[0], torch.Tensor):
            if all(val.shape == out[0].shape for val in out):
                out = torch.stack(out, dim=0) # (bs, t, c)

    elif isinstance(inputs, pd.DataFrame):
        # convert to Tensor
        out = _to_float_tensor(inputs, name="inputs").unsqueeze(-1) # (b, t, 1)

    elif isinstance(inputs, (np.ndarray, torch.Tensor)):
        out = _to_float_tensor(inputs, name="inputs")

    else:
        raise ValueError(
            f"input type {type(inputs)} not supported, should be one of `torch.Tensor`, `np.ndarray`, `pd.DataFrame` or a `list`"
        )

    # case 1: batched tensor:
    is_tensor = True
    if isinstance(out, torch.Tensor):
        # make sure the Tensor has shape (b, t, 1):
        # (b possibly includes the channel dim)
        out, num_var = _check_input_dim(out, has_batch_dim = True)      # (bs, t, 1)
        num_batches  = (len(out) + batch_size - 1) // batch_size

    # case 2: list of tensors (irregular lengths):
    elif isinstance(out, list):
        checked = [_check_input_dim(x, has_batch_dim = False) for x in out] # [(c, t, 1), (c, t, 1), ...]
        num_vars = [x[1] for x in checked]
        if len(set(num_vars)) != 1:
            raise ValueError(
                f"All elements in `inputs` list must have the same number of variates, received {num_vars}."
            )
        num_var = num_vars[0]
        out     = [x[0] for x in checked]

        num_batches = len(out)
        is_tensor   = False

    else:
        raise NotImplementedError
            
    return num_batches, is_tensor, num_var, out


def _check_input_dim(
    x: torch.Tensor,
    has_batch_dim: bool = True
) -> Tuple[torch.Tensor, int]:
    """Convert arbitrary tensors of C channels and T timesteps into 3D univariate tensors.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor to check
    has_batch_dim : bool
        Whether `x` has a first batch dimension
    
    Returns
    -------
    x : torch.Tensor
        3D Tensor of shape `(bs x C, T, 1)` (variable dim in the batch dim)
    
    num_var : int
        number of channels (now hidden in batch dim)

    Raises
    ------
    ValueError
        If a one of the samples has no observation (full of NaNs)
    """

    x = _to_float_tensor(x, name="input")

    if x.ndim == 0 or x.numel() == 0:
        raise ValueError(
            f"Input tensor of shape {tuple(x.shape)} must be non-empty and at least 1D."
        )
    
    if x.ndim == 1:
        x = x.unsqueeze(0).unsqueeze(-1) # (1, t, 1)
    elif x.ndim == 2:
        dim = -1 if has_batch_dim else 0
        x = x.unsqueeze(dim) # (b, t, 1)

    if x.ndim != 3:
        raise ValueError(f"Expected 1D-3D tensor, got {x.ndim}D tensor of shape {tuple(x.shape)}.")

    if torch.isinf(x).any():
        raise ValueError("Input tensor contains infinite values (inf / -inf).")

    # channel independence --> channel in batch dim:
    num_var = x.shape[-1]
    if num_var > 1:
        x = rearrange(x, 'b t c -> (b c) t 1')
    
    # raise error if a sample contains only NaNs:
    if x.isnan().all(dim=1).any():
        raise ValueError(
            f"Input tensor of shape {x.shape} contains at least one sample full of NaNs, stop here"
        )
    
    return x, num_var


def _list_dict_inputs_utils(
    list_inputs: list[dict],
    key: str,
    _future_cov_keys: list
) -> Tuple[torch.Tensor | list | None, list]:

    if not all(isinstance(d, dict) and key in d for d in list_inputs):
        raise ValueError(f"All dict samples must contain the '{key}' key.")

    first_input = list_inputs[0]

    # handle 'target':
    if key == 'target':
        tensors = [_to_float_tensor(d[key], name="target") for d in list_inputs]
        if all(t.shape == tensors[0].shape for t in tensors):
            out = torch.stack(tensors) # (bs, ...)
        else:
            out = tensors

    # handle 'past_covariates' and 'future_covariates'
    else:
        if not all(isinstance(d[key], dict) for d in list_inputs):
            raise ValueError(f"Expected '{key}' values to be dicts for all samples.")

        list_keys = list(first_input[key].keys())
        
        if len(list_keys) == 0:
            if any(len(d[key]) > 0 for d in list_inputs):
                raise ValueError(
                    "Expected all samples in `covars` dicts to have identical covariate keys."
                )
            return None, _future_cov_keys
        
        if len(_future_cov_keys) > 0:
            list_keys = _future_cov_keys.copy()
        if key == 'future_covariates':
            _future_cov_keys = list_keys
        
        if not all(all(k in d[key] for k in list_keys) for d in list_inputs):
            raise ValueError(
                "Expected all samples in `covars` dicts to have identical covariate keys."
            )
        
        out = []
        for d in list_inputs:
            cov_tensors = []
            for k in list_keys:
                t = _to_float_tensor(d[key][k], name=f"{key}['{k}']")
                if t.numel() == 0 or not (t.ndim == 1 or (t.ndim == 2 and 1 in t.shape)):
                    raise ValueError("Expected covariates in a dict to be non-empty 1D Tensors.")
                cov_tensors.append(t.reshape(-1))
            try:
                out.append(torch.stack(cov_tensors, dim=0).unsqueeze(-1))  # (c, t, 1)
            except Exception as err:
                raise ValueError(
                    "For a given sample, all covariates should be aligned and of the same length. "
                    "Check `covars` arg."
                ) from err
        
        # if all samples have the same covariate length, concat along batch dimension:
        if all(x.shape == out[0].shape for x in out):
            out = torch.stack(out, dim = 0) # (bs, c, t, 1)

    return out, _future_cov_keys


def validate_covar_inputs(
    covars: list | torch.Tensor | np.ndarray | None,
    expected_past_lengths: Sequence[int] | None = None,
    expected_future_length: int | None = None,
) -> Tuple[bool, list | torch.Tensor | None]:
    """Check dims and standardize all covariate tensor shapes.

    Parameters
    ----------
    covars : list | torch.Tensor | np.ndarray | None
        Covariates of shape `(T, C)` or `(C, T, 1)`
        (possibly with an extra batch dimension)
    expected_past_lengths : Sequence[int], optional
        Expected per-sample historical lengths when validating dict covariates.
    expected_future_length : int, optional
        Expected horizon length when validating dict future covariates.

    Returns
    -------
    is_cov_tensor : bool
        True if returned covariate is a batch Tensor.
    covar : torch.Tensor or List[torch.Tensor] or None
        Tensor of covariates of shape `(bs, C, T, 1)` if all aligned,
        other a list of covariates of shape `(C, T, 1)`.
    """
    if covars is None:
        return True, None
    
    if isinstance(covars, (np.ndarray, torch.Tensor)):
        covars = _to_float_tensor(covars, name="covars")

    elif isinstance(covars, list):

        if len(covars) == 0:
            raise ValueError("`covars` list must not be empty.")

        if any(isinstance(x, dict) for x in covars):

            if not all(isinstance(x, dict) for x in covars):
                raise ValueError("Cannot mix dict and non-dict elements in `covars`.")

            _future_cov_keys = []

            if 'past_covariates' not in covars[0]:
                warn("no past covariates provided, skip all covariates for forecast")
                return True, None

            has_future = any('future_covariates' in d for d in covars)
            if has_future and not all('future_covariates' in d for d in covars):
                raise ValueError(
                    "Inconsistent covariate keys across `inputs` dicts: some samples provide 'future_covariates' and others do not."
                )

            # convert covariates as Tensor or list[Tensor]:
            future_covars = None
            if has_future:
                future_covars, _future_cov_keys = _list_dict_inputs_utils(covars, key = 'future_covariates', _future_cov_keys = _future_cov_keys)

            past_covars, _future_cov_keys = _list_dict_inputs_utils(covars, key = 'past_covariates', _future_cov_keys = _future_cov_keys)

            if past_covars is None:
                return True, None

            if expected_past_lengths is not None:
                past_lens = (
                    [past_covars.shape[-2]] * len(past_covars)
                    if isinstance(past_covars, torch.Tensor)
                    else [x.shape[-2] for x in past_covars]
                )
                if len(past_lens) != len(expected_past_lengths):
                    raise ValueError(
                        f"Number of covariate samples ({len(past_lens)}) does not match number of target samples ({len(expected_past_lengths)})."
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
                covars = past_covars
            elif isinstance(past_covars, torch.Tensor) and isinstance(future_covars, torch.Tensor):
                if past_covars.shape[1] != future_covars.shape[1]:
                    raise ValueError(
                        f"Past and future covariates do not match, shapes {past_covars.shape} vs {future_covars.shape}. "
                        "Current version assumes the same set of covariates are observed in past-only and future."
                    )
                covars = torch.cat([past_covars, future_covars], dim=-2) # (b, c, t, 1)
            else:
                if any(x_c.shape[0] != x_t.shape[0] for x_c, x_t in zip(past_covars, future_covars)):
                    raise ValueError(
                        "Past and future covariates have different numbers of channels. "
                        "Current version assumes the same set of covariates are observed in past-only and future."
                    )
                covars = [
                    torch.cat([x_c, x_t], dim=-2)
                    for x_c, x_t in zip(past_covars, future_covars)
                ] # list of (c, t, 1)

        else:
            covars = [_to_float_tensor(x, name="covars") for x in covars]

        if isinstance(covars, list) and all(val.shape == covars[0].shape for val in covars):
            covars = torch.stack(covars, dim=0) # (bs, T, c) or (bs, c, T, 1)

    else:
        raise ValueError(
            f"Unsupported type {type(covars)}"
        )

    # case 1: batched tensor:
    is_cov_tensor = True
    if isinstance(covars, torch.Tensor):
        if covars.ndim == 0 or covars.numel() == 0:
            raise ValueError(
                f"Covariate tensor of shape {tuple(covars.shape)} must be non-empty and 1D-4D."
            )
        if torch.isinf(covars).any():
            raise ValueError("Covariate tensor contains infinite values (inf / -inf).")
        if covars.ndim == 1:
            covars = rearrange(covars, 't -> 1 1 t 1') # (bs, c, t, 1)
        elif covars.ndim == 2:
            covars = rearrange(covars, 'b t -> b 1 t 1') # (bs, c, t, 1)
        elif covars.ndim == 3:
            covars = rearrange(covars, 'b t c -> b c t 1') # (bs, c, t, 1)
        elif covars.ndim == 4 and covars.shape[-1] == 1:
            pass # already (bs, c, t, 1)
        else:
            raise ValueError(
                f"Expected 1D-4D covariate tensor (with last dim 1 if 4D), got shape {tuple(covars.shape)}."
            )

    # case 2: list of tensors (irregular lengths):
    elif isinstance(covars, list):
        standardized = []
        for x in covars:
            if x.ndim == 0 or x.numel() == 0:
                raise ValueError(
                    f"Covariate tensor of shape {tuple(x.shape)} must be non-empty and 1D-3D."
                )
            if torch.isinf(x).any():
                raise ValueError("Covariate tensor contains infinite values (inf / -inf).")
            if x.ndim == 1:
                standardized.append(rearrange(x, 't -> 1 1 t 1'))
            elif x.ndim == 2:
                standardized.append(rearrange(x, 't c -> 1 c t 1'))
            elif x.ndim == 3 and x.shape[-1] == 1:
                standardized.append(rearrange(x, 'c t 1 -> 1 c t 1'))
            else:
                raise ValueError(
                    f"Expected 1D-3D covariate tensor in list (with last dim 1 if 3D), got shape {tuple(x.shape)}."
                )
        num_covs = [x.shape[1] for x in standardized]
        if len(set(num_covs)) != 1:
            raise ValueError(
                f"All elements in `covars` list must have the same number of covariates, received {num_covs}."
            )
        covars = standardized
        is_cov_tensor = False

    else:
        raise ValueError(
            f"Unsupported type {type(covars)}"
        )
    
    return is_cov_tensor, covars

