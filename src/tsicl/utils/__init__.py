import torch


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
