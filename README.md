# Perceiver ABT

This branch contains the TS-ICL source snapshot used for the combined ABT
experiment. The parent commit contains the V6a baseline. The same code supports
individual ablations and keeps A0 as the default for older V6a checkpoints.
Select **ABT** explicitly when creating a model from scratch.

```python
from tsicl import Perceiver, PerceiverConfig, TSICL

cfg = PerceiverConfig(experiment="ABT", latent_checkpoint_threshold=12288)
model = Perceiver(cfg)
assert model.count_parameters() == 26_795_135
pipe = TSICL.from_model(model, device="cpu")
```

This example creates random weights. To load a trained Incite EMA export,
use `TSICL("/path/to/abt.ckpt", device="cpu")`. The loader reads
`cfg.experiment` from the checkpoint. An optimizer resume file such as
`train_state.pt` is a different format. Training data and weights are external.

## ABT data flow

1. [Perceiver.forward](src/tsicl/perceiver.py#L198) adds a joint embedding of
   the asinh value, its change from the previous observed history value,
   and elapsed steps divided by 8192. Changes are zero at query positions.
   LOW attention uses step distances. ABT omits the additive Fourier and
   trend embeddings, temporal EMA anchors and separate covariate memory.
2. Each channel retains 32 LOW, 32 MID and 32 HIGH latents. The decoder
   sums LOW and both vector Gabor reconstructions. ABT removes scalar
   wave synthesis and phase folding.
3. Observed future covariate embeddings feed the channel read directly.
   Two [retrieval heads](src/tsicl/experiments.py) then read historical
   target embeddings in parallel. One matches pooled covariate features.
   The other matches periodic phases. Both use the target observation mask.
   These reads add work proportional to history length times horizon.
4. The forecast adds the last valid target in asinh space to every ordered
   quantile. The pipeline restores the original scale.

The [ABT tests](tests/test_abt.py) cover model capacity, gradients, missing
channels and checkpoint round trips. Run them with `uv run --extra dev pytest -q tests/test_abt.py`.

## V6a baseline (A0)

Each covariate is a single trajectory spanning its history and all known query
values in the current forecast block. Use the V5 branch for V5 checkpoints.
Earlier architectures require their original code.

### Baseline model

- All channels use one encoder and a common time origin at the target cutoff.
  Channel zero is the target. Its forecast values are always masked. A covariate
  may have past observations, future observations, or both.
- Each trajectory has 96 latents. Low attention covers the channel's time span.
  The Mid and High Gabor banks preserve phase across the cutoff, with a decaying
  history window and unit envelope for known future times. EMA uses history only. Scaling uses history when available.
  Future-only channels use their observed scenario statistics, preserving
  the raw level for a constant scenario. Query points have unit integration weights, so interleaved
  queries may appear in any order.
- Four blocks alternate attention over channels at each latent position and
  attention over the latents of each channel. Missing channels cannot act as keys.
- The same temporal decoder reconstructs every channel at each query time.
  In parallel, a shared encoder compresses each covariate into 32 past and
  16 future tokens with temporal anchors and learned segment embeddings.
  Each target query reads the available tokens in one attention per covariate.
  These reads augment the decoded covariates before attention across channels.
  The head predicts 99 ordered quantiles without a direct value shortcut.
- With fixed channel and latent counts the model is linear in history plus
  horizon per block. The latent channel interaction is quadratic in channel
  count. No attention matrix spans pairs of forecast timestamps.

The forecast pipeline accepts the same input forms as official TS-ICL:
tensors, NumPy arrays, DataFrames, ragged batches and dictionaries with target,
optional past and future covariates. It prepares the masks,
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

## Reading the baseline code


Start with `TSICL.forecast` in [pipeline.py](src/tsicl/pipeline.py) for inference
or `Perceiver.forward` in [perceiver.py](src/tsicl/perceiver.py) for the model.

1. [inputs.py](src/tsicl/inputs.py) makes one row per target variable and aligns covariates by name.
2. [normalization.py](src/tsicl/normalization.py) estimates trends and scales. The pipeline
   applies the inverse transforms before feeding a block median back into the history.
3. [temporal.py](src/tsicl/temporal.py) converts timestamps to median steps, estimates trends
   and extracts periodic patterns. [layers.py](src/tsicl/layers.py) contains the shared attention blocks.
4. [covariates.py](src/tsicl/covariates.py) implements the two latent attention
   axes, value memory and final channel read.
