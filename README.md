# Perceiver

This branch contains a Perceiver forecaster and its shared input pipeline. It loads a local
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

Inference uses `batch_size` by default. Pass an explicit `token_budget` to
limit batch size based on the number of time points and channels.

## Run locally

```bash
uv sync --extra dev
uv run pytest -q
```

```python
import torch

from tsicl import TSICL

pipe = TSICL("/path/to/best.ckpt", device="cpu")
history = torch.sin(torch.arange(192, dtype=torch.float32) / 4)
point, quantiles = pipe.forecast(history, prediction_length=24)
```

Incite provides the synthetic priors, training recipe, and evaluation. Use the
EMA export from your training run. The model
implementation is in `src/tsicl/perceiver.py` and the shared runtime is in
`src/tsicl/pipeline.py`.
