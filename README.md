# Perceiver ABT

This branch implements the combined ABT architecture. For the original
ablation switches and V6a baseline, use commit `63bc581`.

```python
from tsicl import Perceiver, PerceiverConfig, TSICL

cfg = PerceiverConfig(latent_checkpoint_threshold=12288)
model = Perceiver(cfg)
assert model.count_parameters() == 26_795_135
pipe = TSICL.from_model(model, device="cpu")
```

This example creates random weights. To load a trained Incite EMA export,
use `TSICL("/path/to/abt.ckpt", device="cpu")`. New exports use `perceiver_abt`.
The loader also accepts legacy `perceiver_v6a` exports tagged with
`experiment="ABT"`. Remove `experiment` and `phase_checkpoint_threshold`
from constructor calls. Fresh initialization consumes different random draws
because unused modules are no longer constructed.

## ABT data flow

1. [Perceiver.forward](src/tsicl/perceiver.py) adds a joint embedding of
   the asinh value, its change from the previous observed history value,
   and elapsed steps divided by 8192. Changes are zero at query positions.
   LOW attention uses step distances. ABT omits the additive Fourier and
   trend embeddings, temporal EMA anchors and separate covariate memory.
2. Each channel retains 32 LOW, 32 MID and 32 HIGH latents. The decoder
   sums LOW and both vector Gabor reconstructions. ABT removes scalar
   wave synthesis and phase folding.
3. Observed future covariate embeddings feed the channel read directly.
   Two [retrieval heads](src/tsicl/retrieval.py) then read historical
   target embeddings in parallel. One matches pooled covariate features.
   The other matches periodic phases. Both use the target observation mask.
   These reads add work proportional to history length times horizon.
4. The forecast adds the last valid target in asinh space to every ordered
   quantile. The pipeline restores the original scale.

The [ABT tests](tests/test_abt.py) cover model capacity, gradients, missing
channels and checkpoint round trips. Run them with `uv run --extra dev pytest -q tests/test_abt.py`.

## Inputs and inference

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

## Reading the code


Start with `TSICL.forecast` in [pipeline.py](src/tsicl/pipeline.py) for inference
or `Perceiver.forward` in [perceiver.py](src/tsicl/perceiver.py) for the model.

1. [inputs.py](src/tsicl/inputs.py) makes one row per target variable and aligns covariates by name.
2. [normalization.py](src/tsicl/normalization.py) estimates trends and scales. The pipeline
   applies the inverse transforms before feeding a block median back into the history.
3. [temporal.py](src/tsicl/temporal.py) converts timestamps to median steps
   and extracts periodic patterns. [layers.py](src/tsicl/layers.py) contains the shared attention blocks.
4. [covariates.py](src/tsicl/covariates.py) implements the two latent attention
   axes and final channel read.

### Paired V6a experiments

The optional `tsicl.ablations` module contains the V6a A0 reference, the eight
cells of the A3 × B2 × B5 design including A0, and two additional controls.
A3 disables scalar spectral synthesis, B2 adds the last observed target in
asinh space, and B5 adds associative retrieval. ABT combines further changes.
ABT+keys restores time features only in the associative keys. Use the same
seed to preserve the initialization of common layers across the design.

```python
from tsicl import TSICL
from tsicl.ablations import FactorialConfig, FactorialPerceiver

model = FactorialPerceiver(FactorialConfig(experiment="A3+B2+B5"))
pipeline = TSICL.from_model(model, device="cpu")
```

These experiments export `perceiver_factorial` checkpoints with an explicit
experiment name. Load them with this branch. Existing `perceiver_abt` exports
and the default production model are unchanged. The experimental ABT control
uses historical initialization and the experimental checkpoint format.
