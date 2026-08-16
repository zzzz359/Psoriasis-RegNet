"""StyleGAN2 synthesis network + conditional generator (manuscript Eq. 4)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from psoriasis.models.gan.mapping import ConditionalMappingNetwork
from psoriasis.models.gan.ops import ConstantInput, ModulatedConv2d, ToRGB


def channel_for_res(res: int, channel_multiplier: float = 1.0) -> int:
    """StyleGAN2 channel schedule: min(cmax, cbase / res)."""
    cmax = int(512 * channel_multiplier)
    cbase = int(32768 * channel_multiplier)
    return max(16, min(cmax, cbase // res))


def _inject_noise(x: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    """Add per-pixel Gaussian noise scaled by a learnable per-channel weight."""
    noise = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device, dtype=x.dtype)
    return x + strength.view(1, -1, 1, 1) * noise


class SynthesisBlock(nn.Module):
    """Two modulated-conv layers (+ noise, + toRGB) at one resolution."""

    def __init__(self, in_ch: int, out_ch: int, w_dim: int):
        super().__init__()
        self.conv1 = ModulatedConv2d(in_ch, out_ch, 3, w_dim)
        self.conv2 = ModulatedConv2d(out_ch, out_ch, 3, w_dim)
        self.to_rgb = ToRGB(out_ch, w_dim)
        self.noise1 = nn.Parameter(torch.zeros(()))
        self.noise2 = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor, style: torch.Tensor,
                prev_rgb: torch.Tensor | None = None):
        x = _inject_noise(self.conv1(x, style), self.noise1)
        x = F.leaky_relu(x, 0.2)
        x = _inject_noise(self.conv2(x, style), self.noise2)
        x = F.leaky_relu(x, 0.2)
        rgb = self.to_rgb(x, style, prev_rgb)
        return x, rgb


class SynthesisNetwork(nn.Module):
    """Progressive synthesis from a 4x4 constant to the target resolution."""

    def __init__(self, w_dim: int, resolution: int, channel_multiplier: float = 1.0):
        super().__init__()
        if not (resolution & (resolution - 1) == 0):
            raise ValueError("resolution must be a power of two")
        self.resolution = resolution
        self.ch4 = channel_for_res(4, channel_multiplier)

        self.const = ConstantInput(self.ch4)
        self.conv1 = ModulatedConv2d(self.ch4, self.ch4, 3, w_dim)
        self.to_rgb1 = ToRGB(self.ch4, w_dim)
        self.noise1 = nn.Parameter(torch.zeros(()))

        self.blocks = nn.ModuleList()
        res = 8
        while res <= resolution:
            in_ch = channel_for_res(res // 2, channel_multiplier)
            out_ch = channel_for_res(res, channel_multiplier)
            self.blocks.append(SynthesisBlock(in_ch, out_ch, w_dim))
            res *= 2

    def forward(self, style: torch.Tensor) -> torch.Tensor:
        x = self.const(style.size(0))
        x = _inject_noise(self.conv1(x, style), self.noise1)
        x = F.leaky_relu(x, 0.2)
        rgb = self.to_rgb1(x, style)

        for block in self.blocks:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x, rgb = block(x, style, rgb)
        return rgb


class PsoriasisGenerator(nn.Module):
    """Conditional generator: (z, c) -> 1024x1024 lesion image."""

    def __init__(self, latent_dim: int = 128, cond_dim: int = 3, w_dim: int = 512,
                 resolution: int = 1024, channel_multiplier: float = 1.0,
                 map_z_layers: int = 8, map_c_layers: int = 4):
        super().__init__()
        self.mapping = ConditionalMappingNetwork(
            latent_dim, cond_dim, w_dim, map_z_layers, map_c_layers
        )
        self.synthesis = SynthesisNetwork(w_dim, resolution, channel_multiplier)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        w = self.mapping(z, c)
        return self.synthesis(w)

    def get_style(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.mapping(z, c)
