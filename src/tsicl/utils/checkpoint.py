from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

# Keys from older checkpoints removed during model simplification.
_LEGACY_TOP_LEVEL_KEYS: tuple[str, ...] = ("apply_asinh_transform",)
_LEGACY_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "encoder": (
        "input_dim",
        "num_channels",
        "include_pos_in_value",
        "use_kl",
        "headwise_attn_output_gate",
        "decoder_ff",
        "encode_geo",
        "bottleneck_index",
    ),
    "head": (
        "quantile_median",
        "norm_first",
    ),
}


def resolve_checkpoint_path(
    model_path: str | Path | None = None,
    checkpoint_version: str = "tsicl-v1.ckpt",
    allow_auto_download: bool = True,
    hf_repo_id: str = "taharnbl/TS-ICL",
) -> Path:
    """Resolve a local checkpoint path, downloading from Hugging Face Hub if allowed.

    - If `model_path` is None, looks up `checkpoint_version` in the local HF cache and
      downloads it from `hf_repo_id` if missing (when `allow_auto_download=True`).
    - If `model_path` is provided and exists on disk, returns it directly.
    - If `model_path` does not exist and `allow_auto_download=True`, downloads the
      checkpoint to that exact path.

    Raises `ValueError` if the checkpoint cannot be found and auto-download is disabled.

    Credits: TabICL repo, https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_sklearn/regressor.py
    """
    if model_path is None:
        try:
            return Path(
                hf_hub_download(
                    repo_id=hf_repo_id,
                    filename=checkpoint_version,
                    local_files_only=True,
                )
            )
        except LocalEntryNotFoundError:
            if not allow_auto_download:
                raise ValueError(
                    f"Checkpoint '{checkpoint_version}' not cached and automatic download is disabled.\n"
                    f"Set allow_auto_download=True to download the checkpoint from Hugging Face Hub ({hf_repo_id})."
                )
            print(
                f"Checkpoint '{checkpoint_version}' not cached.\n"
                f" Downloading from Hugging Face Hub ({hf_repo_id}).\n"
            )
            return Path(hf_hub_download(repo_id=hf_repo_id, filename=checkpoint_version))

    path = Path(model_path)
    if path.exists():
        return path

    if not allow_auto_download:
        raise ValueError(
            f"Checkpoint not found at '{path}' and automatic download is disabled.\n"
            f"Either provide a valid checkpoint path, or set allow_auto_download=True to download "
            f"'{checkpoint_version}' from Hugging Face Hub ({hf_repo_id})."
        )

    print(
        f"Checkpoint not found at '{path}'.\n"
        f"Downloading '{checkpoint_version}' from Hugging Face Hub ({hf_repo_id}) to this location.\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = hf_hub_download(
        repo_id=hf_repo_id,
        filename=checkpoint_version,
        local_dir=path.parent,
    )
    Path(cache_path).rename(path)
    return path


def _strip_legacy_config_keys(config: dict) -> dict:
    """Remove deprecated Hydra config keys in-place so legacy checkpoints instantiate cleanly."""
    for key in _LEGACY_TOP_LEVEL_KEYS:
        config.pop(key, None)
    for section, keys in _LEGACY_CONFIG_KEYS.items():
        if section in config:
            for key in keys:
                config[section].pop(key, None)
    return config


def load_checkpoint(
    model_path: str | Path | None = None,
    checkpoint_version: str = "tsicl-v1.ckpt",
    allow_auto_download: bool = True,
    hf_repo_id: str = "taharnbl/TS-ICL",
) -> dict:
    """Resolve, load on CPU (`weights_only=True`), and sanitize a TS-ICL checkpoint dict.

    Validates that `'config'` is present and strips legacy Hydra keys before returning.
    """
    resolved_path = resolve_checkpoint_path(
        model_path=model_path,
        checkpoint_version=checkpoint_version,
        allow_auto_download=allow_auto_download,
        hf_repo_id=hf_repo_id,
    )
    checkpoint = torch.load(resolved_path, map_location="cpu", weights_only=True)
    if "config" not in checkpoint:
        raise ValueError("The checkpoint doesn't contain the model configuration.")

    _strip_legacy_config_keys(checkpoint["config"])
    return checkpoint
