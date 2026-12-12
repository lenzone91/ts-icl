import pytest
import torch

from tsicl.normalization import Standardizer
from tsicl.temporal import TimeGrid


@pytest.mark.parametrize("eps", [0.0, 1e-7])
def test_standardizer_handles_missing_and_flat_channels(eps):
    x = torch.tensor([[1.0, torch.nan, 3.0], [2.0, 2.0, 2.0], [torch.nan] * 3])
    scaler = Standardizer.fit(x, eps=eps)
    torch.testing.assert_close(scaler.std[:, 0], torch.tensor([1.0 + eps, 1.0, 1.0]))
    torch.testing.assert_close(scaler.mean[:, 0], torch.tensor([2.0, 2.0, 0.0]))
    torch.testing.assert_close(scaler.denormalize(scaler.normalize(x)), x, equal_nan=True)


def test_time_grid_uses_only_history_for_scale():
    ctx, query = TimeGrid.from_coords(
        torch.tensor([0.0, 2.0, 4.0, 10.0]).view(1, -1, 1),
        torch.tensor([12.0, 1.0, 100.0]).view(1, -1, 1),
    )
    torch.testing.assert_close(ctx.steps.flatten(), torch.tensor([-5.0, -4.0, -3.0, 0.0]))
    torch.testing.assert_close(query.steps.flatten(), torch.tensor([1.0, -4.5, 45.0]))
    torch.testing.assert_close(query.normalized.flatten(), torch.tensor([0.2, -0.9, 2.0]))
