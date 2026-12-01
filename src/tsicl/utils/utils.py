from typing import Generator, List

import torch


def batchify(
    x: torch.Tensor | List[torch.Tensor] | None,
    batch_size: int,
    device: torch.device | None = None,
    batch_len: int = 0
) -> Generator[torch.Tensor | None, None, None]:
    """Convert tensor or list into batches of desired size + move to device.
    
    Parameters
    ----------
    x : torch.Tensor | List[torch.Tensor] | None
        Tensor with first dimension as batch dim, or list of tensors.
    
    batch_size : int
        Batch size.
    
    device : torch.device, optinal
        Where to move the batch data to.
    
    batch_len : int
        If `x` is None, yield None `batch_len` times.

    Returns
    -------

    out : Generator
        Iterator over batches.
    """

    if device is None:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    if isinstance(x, list):
        for item in x:
            yield item.to(device)
        
    elif isinstance(x, torch.Tensor):

        for ii in range(0, len(x), batch_size):
            yield x[ii : ii + batch_size].to(device)

    elif x is None:
        assert batch_len > 0
        for ii in range(batch_len):
            yield None

    else:
        raise NotImplementedError(
            f"`x` should be a `Tensor` or a list of `Tensor` or `None`, received {type(x)} instead"
        )


def make_grid(
    grid_length: int,
    num_samples: int,
    end_point: float = 1.0,
    start_point: float = 0.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Create a grid of time coords in [start_point, end_point].

    Returns
    -------
    torch.Tensor of shape `(num_samples, grid_length, 1)`.
    """
    return (
        torch.linspace(start_point, end_point, grid_length, dtype=torch.float32, device=device)
        .view(1, -1, 1)
        .expand(num_samples, -1, -1)
    )
