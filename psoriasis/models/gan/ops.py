"""Low-level StyleGAN2 building blocks.

This implements the weight-modulation + demodulation formulation of StyleGAN2.
Equation 9 in the manuscript describes the conceptual AdaIN injection
(``AdaIN(F, w) = gamma(w) * (F - mu)/sigma + beta(w)``); StyleGAN2 refines it
by *folding* the per-sample style into the convolution weights and normalizing
them (demodulation), which removes the need for explicit feature-map
normalization while retaining the same style-control semantics.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FullyConnectedLayer(nn.Module):
    """A (Linear + bias) layer with a configurable activation."""

    def __init__(self, in_dim: int, out_dim: int, activation: str = "linear",
                 lr_mul: float = 1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) / math.sqrt(in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.activation = activation
        self.lr_mul = lr_mul

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.linear(x, self.weight * self.lr_mul, self.bias * self.lr_mul)
        if self.activation == "lrelu":
            x = F.leaky_relu(x, 0.2)
        elif self.activation == "relu":
            x = F.relu(x)
        return x


class ModulatedConv2d(nn.Module):
    """Style-modulated convolution with optional demodulation (StyleGAN2)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, w_dim: int,
                 demodulate: bool = True):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.demodulate = demodulate
        self.padding = (kernel_size - 1) // 2

        self.weight = nn.Parameter(
            torch.randn(1, out_ch, in_ch, kernel_size, kernel_size)
        )
        self.affine = FullyConnectedLayer(w_dim, in_ch, activation="lrelu")
        self.bias = nn.Parameter(torch.zeros(1, out_ch, 1, 1))

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        batch, in_ch, h, w = x.shape

        style = self.affine(style).view(batch, 1, in_ch, 1, 1)  # (B,1,C,1,1)
        weight = self.weight * style                     # (B, Cout, Cin, k, k)

        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum(dim=(2, 3, 4), keepdim=True) + 1e-8)
            weight = weight * demod                      # unit-output-energy weights

        # grouped convolution: each sample gets its own (modulated) filters
        weight = weight.view(batch * self.out_ch, in_ch, self.kernel_size, self.kernel_size)
        x = x.view(1, batch * in_ch, h, w)
        x = F.conv2d(x, weight, padding=self.padding, groups=batch)
        x = x.view(batch, self.out_ch, h, w)
        return x + self.bias


class ToRGB(nn.Module):
    """Project feature maps to a 3-channel RGB image with style modulation."""

    def __init__(self, in_ch: int, w_dim: int):
        super().__init__()
        self.conv = ModulatedConv2d(in_ch, 3, 1, w_dim, demodulate=False)
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, style: torch.Tensor, prev: Optional[torch.Tensor] = None):
        rgb = self.conv(x, style) + self.bias
        if prev is not None:
            rgb = rgb + F.interpolate(prev, size=rgb.shape[2:], mode="bilinear",
                                      align_corners=False)
        return rgb


class ConstantInput(nn.Module):
    """Learned constant 4x4 feature map broadcast across the batch."""

    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1, channels, 4, 4))

    def forward(self, batch: int) -> torch.Tensor:
        return self.weight.repeat(batch, 1, 1, 1)


def blur2d(x: torch.Tensor) -> torch.Tensor:
    """Separable [1,2,1] box-blur used before discriminator downsampling.

    Applied per-channel via grouped convolution (matches StyleGAN2's anti-
    aliasing blur).
    """
    c = x.shape[1]
    kernel = torch.tensor([1.0, 2.0, 1.0], device=x.device, dtype=x.dtype)
    kernel = kernel / kernel.sum()

    x = F.pad(x, (1, 1, 0, 0), mode="reflect")
    x = F.conv2d(x, kernel.view(1, 1, 1, 3).repeat(c, 1, 1, 1), groups=c)
    x = F.pad(x, (0, 0, 1, 1), mode="reflect")
    x = F.conv2d(x, kernel.view(1, 1, 3, 1).repeat(c, 1, 1, 1), groups=c)
    return x
