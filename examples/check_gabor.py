"""One reproducible forward/backward pass with the default Gabor ICL configuration."""

import numpy as np
import torch

from tsicl import TSICL, Perceiver, PerceiverConfig


def main():
    np.random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.manual_seed_all(42)
        torch.cuda.reset_peak_memory_stats()
        print(torch.cuda.get_device_name())
    model = Perceiver(PerceiverConfig())
    pipe = TSICL.from_model(model, device=device)
    x = torch.randn(2, 8192, 1, device=device)
    cov = torch.randn(2, 4, 8912, 1, device=device)
    y = torch.randn(2, 720, 1, device=device)
    cov[0, :, 8192:] = torch.nan
    cov[1, 0, :8192] = torch.nan
    cov[1, 1, 8192:] = torch.nan
    pred, target = pipe.forward_train(x, y, cov)
    assert pred.shape == (2, 720, 99)
    assert pred.isfinite().all() and (pred.diff(dim=-1) >= 0).all()
    (pred - target).square().mean().backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    print(device, model.count_parameters(), tuple(pred.shape), "finite gradients")
    if device == "cuda":
        print("Peak allocated MiB", round(torch.cuda.max_memory_allocated() / 2**20))


if __name__ == "__main__":
    main()
