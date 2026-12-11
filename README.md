# Perceiver

This branch contains a Perceiver forecaster and its shared input pipeline. It loads a local
Incite checkpoint with `cfg` and `ema` entries. The covariate projection expects 12 features. Earlier
checkpoints with a six-feature projection cannot be loaded directly.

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
EMA export from your training run.

## Reading the code

Start with `TSICL.forecast` in [pipeline.py](src/tsicl/pipeline.py) for inference
or `Perceiver.forward` in [perceiver.py](src/tsicl/perceiver.py) for the model.

1. [inputs.py](src/tsicl/inputs.py) makes one row per target variable and aligns covariates by name.
2. [normalization.py](src/tsicl/normalization.py) estimates trends and scales. The pipeline
   applies the inverse transforms before feeding a block median back into the history.
3. [temporal.py](src/tsicl/temporal.py) converts timestamps to median steps, estimates trends
   and extracts periodic patterns. [layers.py](src/tsicl/layers.py) contains the shared attention blocks.
4. [covariates.py](src/tsicl/covariates.py) learns how the target responds to known covariate values.
   Each channel contributes its value, three changes with their slopes and elapsed times,
   and deviations from two exponential means. Interleaved queries are reordered on the CPU
   for feature extraction and returned in their original order.
