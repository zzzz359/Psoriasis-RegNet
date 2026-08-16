"""Conditional StyleGAN2 discriminator (WGAN-GP critic).

The critic is a residual network with a projection-based condition head, so its
score is ``D(x|c)`` — the manuscript's WGAN-GP objective (Eq. 10) uses a
condition-aware discriminator ``D(x|c)``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from psoriasis.models.gan.generator import channel_for_res
from psoriasis.models.gan.ops import FullyConnectedLayer, blur2d


class DiscriminatorBlock(nn.Module):
    """Residual block with optional blur + average-pool downsampling."""

    def __init__(self, in_ch: int, out_ch: int, downsample: bool = False):
        super().__init__()
        self.downsample = downsample
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip(x)
        out = self.conv1(x)
        out = F.leaky_relu(out, 0.2)
        out = self.conv2(out)
        out = F.leaky_relu(out, 0.2)
        if self.downsample:
            out = F.avg_pool2d(blur2d(out), 2)
            skip = F.avg_pool2d(blur2d(skip), 2)
        return (out + skip) / math.sqrt(2.0)


class MinibatchStddev(nn.Module):
    """Append a channel carrying the mean over-batch standard deviation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        std = x.std(dim=0, keepdim=True).mean()  # scalar
        std = std.expand(x.size(0), 1, x.size(2), x.size(3))
        return torch.cat([x, std], dim=1)


class ConditionalDiscriminator(nn.Module):
    """Residual critic producing a scalar ``D(x|c)`` score (no sigmoid)."""

    def __init__(self, resolution: int, cond_dim: int = 3,
                 channel_multiplier: float = 1.0, w_dim: int = 512):
        super().__init__()
        n_blocks = int(math.log2(resolution)) - 1
        ch = [
            channel_for_res(resolution // (2 ** i), channel_multiplier)
            for i in range(n_blocks)
        ]

        self.from_rgb = nn.Conv2d(3, ch[0], 1)
        blocks = []
        for i in range(n_blocks - 1):
            blocks.append(DiscriminatorBlock(ch[i], ch[i + 1], downsample=True))
        blocks.append(DiscriminatorBlock(ch[-1], ch[-1], downsample=False))
        self.blocks = nn.Sequential(*blocks)

        self.minibatch = MinibatchStddev()
        self.final_conv = nn.Conv2d(ch[-1] + 1, ch[-1], 3, padding=1)

        # projection conditioning (Miyato-style)
        self.embed = nn.Sequential(
            FullyConnectedLayer(cond_dim, w_dim, activation="lrelu"),
            FullyConnectedLayer(w_dim, ch[-1], activation="lrelu"),
        )
        self.fc_score = nn.Linear(ch[-1] * 4 * 4, 1)
        self.fc_cond = nn.Linear(ch[-1] * 4 * 4, ch[-1])

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = self.from_rgb(x)
        x = self.blocks(x)
        x = self.minibatch(x)
        x = F.leaky_relu(self.final_conv(x), 0.2)
        h = x.flatten(1)

        score = self.fc_score(h)
        cond = self.embed(c)
        proj = (cond * self.fc_cond(h)).sum(dim=1, keepdim=True)
        return score + proj
