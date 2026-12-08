"""Token-budget sizing and OOM recovery helpers for `TSICL` inference."""

from __future__ import annotations

import os

import torch

# Initial token budget on CUDA (`token_budget="auto"`), halved permanently on each OOM error.
AUTO_TOKEN_BUDGET = 2**22

# Empirical peak host / MPS memory per token in FP32 for automatic budget sizing.
CPU_BYTES_PER_TOKEN = 80_000
MPS_BYTES_PER_TOKEN = 100_000


def cpu_token_budget(ram_fraction: float = 0.5) -> int:
    """Estimate a safe per-batch token budget fitting within `ram_fraction` of system RAM."""
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        try:
            import psutil

            ram = psutil.virtual_memory().total
        except ImportError:
            ram = 16 * 2**30
    return max(1, int(ram * ram_fraction / CPU_BYTES_PER_TOKEN))


def mps_token_budget(memory_fraction: float = 0.3) -> int:
    """Estimate a safe per-batch token budget fitting within `memory_fraction` of Metal memory."""
    try:
        memory = torch.mps.recommended_max_memory()
    except (AttributeError, RuntimeError):
        return cpu_token_budget(memory_fraction / 2)
    return max(1, int(memory * memory_fraction / MPS_BYTES_PER_TOKEN))


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def is_out_of_memory(err: BaseException) -> bool:
    """Return True for CUDA or MPS out-of-memory exceptions."""
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(err, RuntimeError) and "out of memory" in str(err).lower() and (
        "mps" in str(err).lower() or "cuda" in str(err).lower()
    )


def empty_cache(device: torch.device | str | None) -> None:
    """Release cached allocator blocks after an out-of-memory error."""
    kind = torch.device(device).type if device is not None else ""
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif kind == "mps" and mps_available():
        torch.mps.empty_cache()
