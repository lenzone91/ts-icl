from typing import Sequence

import torch
import torch.nn as nn


class MultiScaleNeRFEncoding(nn.Module):

    def __init__(
        self,
        num_freqs_per_scale: int,
        log_sampling: bool = True,
        include_input: bool = False,
        input_dim: int = 3,
        base_freq: int = 2,
        scales: Sequence[int] = [3, 4, 5],
        use_pi: bool = True,
        disjoint: bool = True,
    ):
        super().__init__()

        self.num_freqs_per_scale = num_freqs_per_scale
        self.log_sampling = log_sampling
        self.include_input = include_input
        self.input_dim = input_dim
        self.base_freq = base_freq
        self.scales = scales
        self.use_pi = use_pi
        self.disjoint = disjoint

        # Initialize bands for each scale
        # self.bands = nn.ParameterDict(self.initialize_bands(scales))
        dict_bands = self.initialize_bands(scales)
        self.band_names = list(dict_bands.keys())
        for key, band in dict_bands.items(): 
            self.register_buffer(key, band)

        # Calculate output dimension
        self.out_dim = 0
        if include_input:
            self.out_dim += input_dim
        for scale in scales:
            self.out_dim += (
                num_freqs_per_scale * input_dim * 2
            )  # sin and cos for each frequency band

        if include_input:
            self.out_dim_per_scale = num_freqs_per_scale * input_dim * 2 + 1
        else:
            self.out_dim_per_scale = num_freqs_per_scale * input_dim * 2 

    def initialize_bands(self, scales):
        s = [0] + scales
        bands = {}
        for j in range(len(s) - 1):
            if self.disjoint:
                start, end = s[j], s[j + 1]
            else:
                start, end = s[0], s[j + 1]

            if self.log_sampling:
                band = self.base_freq ** torch.linspace(
                    start, end, steps=self.num_freqs_per_scale
                )
            else:
                band = torch.linspace(
                    self.base_freq**start,
                    self.base_freq**end,
                    steps=self.num_freqs_per_scale,
                )
            if self.use_pi:
                band = band * torch.pi
            bands[f"{s[j+1]}".replace('.','_')] = band
            # bands[f"{s[j+1]}"] = nn.Parameter(band, requires_grad=False)

        return bands

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Vectorized multi-scale Fourier encoding across all frequency bands at once."""
        bands = torch.stack([getattr(self, name) for name in self.band_names], dim=0)  # (S, F)
        b, n = coords.shape[0], coords.shape[1]
        num_scales = len(self.band_names)
        winded = (coords[:, :, None, :, None] * bands[None, None, :, None, :]).reshape(b, n, num_scales, -1)
        sin_cos = torch.cat([torch.sin(winded), torch.cos(winded)], dim=-1)
        if self.include_input:
            coords_exp = coords.unsqueeze(-2).expand(-1, -1, num_scales, -1)
            return torch.cat([coords_exp, sin_cos], dim=-1)
        return sin_cos

class NeRFEncoding(nn.Module):
    """PyTorch implementation of regular positional embedding, as used in the original NeRF and Transformer papers."""

    def __init__(
        self,
        num_freq: int,
        max_freq_log2: int,
        log_sampling: bool = True,
        include_input: bool = True,
        min_freq_log2: int = 0,
        input_dim: int = 3,
        base_freq: float | int = 2,
    ) -> None:
        
        """Initialize the module.
        Args:
            num_freq (int): The number of frequency bands to sample.
            max_freq_log2 (int): The maximum frequency.
                                 The bands will be sampled at regular intervals in [0, 2^max_freq_log2].
            log_sampling (bool): If true, will sample frequency bands in log space.
            include_input (bool): If true, will concatenate the input.
            input_dim (int): The dimension of the input coordinate space.
        Returns:
            (void): Initializes the encoding.
        """

        super().__init__()

        self.num_freq      = num_freq
        self.max_freq_log2 = max_freq_log2
        self.log_sampling  = log_sampling
        self.include_input = include_input
        self.out_dim  = 0
        self.base_freq     = base_freq

        if include_input:
            self.out_dim += input_dim

        if self.log_sampling:
            bands = self.base_freq ** torch.linspace(
                min_freq_log2, max_freq_log2, steps=num_freq
            ) # [num_freq,]
        else:
            bands = self.base_freq * torch.arange(
                min_freq_log2, num_freq, 1
                )

        bands = bands.to(dtype=torch.float32) # [num_freq,]

        # The out_dim is really just input_dim + num_freq * input_dim * 2 (for sin and cos)
        self.out_dim += bands.shape[0] * input_dim * 2
        self.register_buffer('bands', bands)
        # self.bands = nn.Parameter(self.bands).requires_grad_(False)

    def forward(
        self,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        
        """Embeds the coordinates.
        Args:
            coords (torch.FloatTensor): Coordinates of shape [N, input_dim]
        Returns:
            (torch.FloatTensor): Embeddings of shape [N, input_dim + out_dim] or [N, out_dim].
        """
        
        N = coords.shape[0]
        winded = (coords[...,None, :] * self.bands[None,None,:,None]).reshape(
            N, coords.shape[1], coords.shape[-1] * self.num_freq)
        encoded = torch.cat([torch.sin(winded*2*torch.pi), torch.cos(winded*2*torch.pi)], dim=-1)
        if self.include_input:
            encoded = torch.cat([coords, encoded], dim=-1)

        return encoded
