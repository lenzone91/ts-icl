# Perceiver V4

V4 learns separate memories for observed history and known future trajectories.
Use a V4 checkpoint. V3.3.2 and compact checkpoints require the code that trained them.

## Model

- The target and each covariate use 96 history tokens (32 low, 32 mid, 32 high).
  Past covariate tokens include the observed target binding.
- Each known channel has 32 additional learned queries anchored across its forecast
  horizon. These tokens read observed future values, then the same channel's history.
  All channels share the encoder. Only channels with history and at least one known
  future value contribute to the future memory.
- Four blocks update the target alone. Each applies self-attention, an independent
  past read, an independent future read and a feed-forward layer. Empty memories
  contribute zero. A known value can inform predictions at other horizon steps.
- The compact temporal decoder uses the resulting target latents, Gabor banks and
  phase folding. The head constructs 99 ordered quantiles from positive gaps.
- The pipeline fits covariate statistics on history and applies them to both segments.
  Future values cannot change the historical representation through normalization.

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
4. [covariates.py](src/tsicl/covariates.py) implements the paired future encoder
   and the target blocks. The forward pass in [perceiver.py](src/tsicl/perceiver.py)
   constructs both memory masks before applying the blocks.
