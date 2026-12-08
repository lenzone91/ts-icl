from typing import Sequence

import torch
import torch.nn as nn


class MultiScaleNeRFEncoding(nn.Module):
    """1D multi-band log-spaced Fourier positional encoding with disjoint octave bands.

    Maps scalar timestamps `t` of shape `(B, T, 1)` to `(B, T, S, 1 + 2 * num_freqs_per_scale)`
    by concatenating `[t, sin(pi * f * t), cos(pi * f * t)]` for each scale band in `scales`.
    When `perc_freq_tokens > 0`, reserves `2 * int(perc_freq_tokens * num_freqs_per_scale)`
    extra query dimensions per scale for learnable frequency tokens concatenated by the caller.

    Parameters
    ----------
    num_freqs_per_scale : int
        Number of log-spaced frequencies sampled per scale band.
    scales : Sequence[int], default=(3, 4, 5)
        Upper log2 frequency bounds defining disjoint octave bands `[2^0, 2^s_0], [2^s_0, 2^s_1], ...`.
    perc_freq_tokens : float, default=0.0
        Fraction of `num_freqs_per_scale` added as learnable `(sin/cos-paired)` query tokens per scale.
    """

    def __init__(
        self,
        num_freqs_per_scale: int,
        scales: Sequence[int] = (3, 4, 5),
        perc_freq_tokens: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= perc_freq_tokens <= 1.0:
            raise ValueError(f"perc_freq_tokens must be in [0, 1], got {perc_freq_tokens}.")

        self.num_freqs_per_scale = num_freqs_per_scale
        self.scales = scales
        self.add_freq_tokens = perc_freq_tokens > 0.0
        self.num_tokens_per_scale = int(perc_freq_tokens * num_freqs_per_scale) if self.add_freq_tokens else 0
        self.out_dim_per_scale = 1 + 2 * num_freqs_per_scale + 2 * self.num_tokens_per_scale
        self.out_dim = 1 + len(scales) * (2 * num_freqs_per_scale + 2 * self.num_tokens_per_scale)

        self.band_names: list[str] = []
        bounds = [0, *scales]
        for start, end in zip(bounds, bounds[1:]):
            band = (2.0 ** torch.linspace(start, end, steps=num_freqs_per_scale)) * torch.pi
            name = f"{end}".replace(".", "_")
            self.band_names.append(name)
            self.register_buffer(name, band)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Encode 1D coordinates `(B, T, 1)` into `(B, T, S, 1 + 2 * num_freqs_per_scale)`."""
        bands = torch.stack([getattr(self, name) for name in self.band_names], dim=0)  # (S, F)
        coords_exp = coords.unsqueeze(-2)  # (B, T, 1, 1)
        winded = coords_exp * bands  # (B, T, S, F)
        return torch.cat(
            [coords_exp.expand(-1, -1, len(self.band_names), -1), torch.sin(winded), torch.cos(winded)],
            dim=-1,
        )


class NeRFEncoding(nn.Module):
    """1D log-spaced Fourier positional encoding `[t, sin(2*pi*f*t), cos(2*pi*f*t)]`.

    Parameters
    ----------
    num_freq : int
        Number of log-spaced frequency bands sampled between `2^0` and `2^max_freq_log2`.
    max_freq_log2 : int
        Maximum frequency exponent in log2 scale.
    """

    def __init__(self, num_freq: int, max_freq_log2: int) -> None:
        super().__init__()
        self.num_freq = num_freq
        self.max_freq_log2 = max_freq_log2
        self.out_dim = 1 + 2 * num_freq
        bands = (2.0 ** torch.linspace(0, max_freq_log2, steps=num_freq)).to(dtype=torch.float32)
        self.register_buffer("bands", bands)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Encode 1D coordinates `(B, T, 1)` into `(B, T, 1 + 2 * num_freq)`."""
        winded = (coords * self.bands) * (2 * torch.pi)  # (B, T, F)
        return torch.cat([coords, torch.sin(winded), torch.cos(winded)], dim=-1)
