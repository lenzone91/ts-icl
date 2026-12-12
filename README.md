# Perceiver V5

Each covariate is a single trajectory spanning its history and all known query
values in the current forecast block. Use the V5 branch for V5 checkpoints.
Earlier architectures require their original code.

## Model

- All channels use one encoder and a common time origin at the target cutoff.
  Channel zero is the target. Its forecast values are always masked. A covariate
  needs at least one observation in the lookback to provide a usable scale.
- Each trajectory has 96 latents. Low attention covers the channel's time span.
  The Mid and High Gabor banks preserve phase across the cutoff, with a decaying
  history window and unit envelope for known future times. EMA and normalization
  use history only. Query points have unit integration weights, so interleaved
  queries may appear in any order.
- Four blocks alternate attention over channels at each latent position and
  attention over the latents of each channel. Missing channels cannot act as keys.
- The same temporal decoder reconstructs every channel at each query time.
  The model adds the observed value embedding to each decoded covariate wherever
  that value is known. Missing values add exactly zero. The target reads these
  channels at the same timestamp and predicts 99 ordered quantiles.
- With fixed channel and latent counts the model is linear in history plus
  horizon per block. The latent channel interaction is quadratic in channel
  count. No attention matrix spans pairs of forecast timestamps.

The forecast pipeline accepts the same input forms as official TS-ICL:
tensors, NumPy arrays, DataFrames, ragged batches and dictionaries with target,
past covariates and optional known future covariates. It prepares the masks,
scales and time coordinates, then calls the Perceiver directly.
`forward_train` shares that preprocessing on raw batches from Incite.
The model returns its raw quantiles in `asinh` space and the forecast pipeline
restores the data scale. Optional inference augmentations can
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
4. [covariates.py](src/tsicl/covariates.py) implements the two latent attention
   axes and the final timestamp-aligned read.
