# Augmented Perceiver V3.3.2

This TS-ICL fork branch contains the model used in the Incite V3.3.2 experiment
and the preprocessing and inference pipeline needed to use it. It loads a local
Incite checkpoint with `cfg` and `ema` entries. The original weights of the 96-latent
model load directly.

## Model

- The temporal encoder combines log-recency latents, multi-scale EMA and gated Gabor banks.
- The phase bank folds the context over selected periods. Its middle-frequency band uses 168 bins.
- The functional branch binds covariates to the locally centered and de-seasonalized target.
- The prediction head returns 99 quantiles from 0.01 to 0.99 for the experiment checkpoint.

The forecast pipeline accepts the same input forms as official TS-ICL:
tensors, NumPy arrays, DataFrames, ragged batches and dictionaries with target,
past covariates and optional known future covariates. It prepares the masks,
scales and time coordinates, then calls the Perceiver directly.
`forward_train` shares that preprocessing on raw batches from Incite.
The model returns its raw quantiles in `asinh` space and the forecast pipeline
sorts them and restores the data scale. Optional inference augmentations can
be applied by the caller.

## Run locally

```bash
uv sync --extra dev
uv run pytest -q
```

```python
import torch

from tsicl import TSICL

pipe = TSICL("/path/to/v332/best.ckpt", device="cpu")
history = torch.sin(torch.arange(192, dtype=torch.float32) / 4)
point, quantiles = pipe.forecast(history, prediction_length=24)
```

Incite provides the synthetic priors, training recipe, and evaluation. Use the
V3.3.2 EMA export from that run, such as `best.ckpt` at 27,000 steps. The model
implementation is in `src/tsicl/perceiver.py` and the shared runtime is in
`src/tsicl/pipeline.py`.
