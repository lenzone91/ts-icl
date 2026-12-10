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

The public pipeline carries over forecasting, imputation, latent extraction
and `forward_train` with shared normalization. The original experiment trained on
forecasting with masked histories. The imputation entry point uses the same
weights.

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
