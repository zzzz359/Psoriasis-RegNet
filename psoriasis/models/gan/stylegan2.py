"""Psoriasis-GAN — conditional StyleGAN2-ADA wrapper.

Bundles the conditional generator and the conditional WGAN-GP critic, and
provides a convenient :meth:`generate` for sampling virtual lesions at a given
``c = [E, S, I]`` condition.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from psoriasis.models.gan.discriminator import ConditionalDiscriminator
from psoriasis.models.gan.generator import PsoriasisGenerator

# public alias matching the manuscript's naming
PsoriasisDiscriminator = ConditionalDiscriminator


class PsoriasisGAN(nn.Module):
    """Generator + discriminator pair for conditional lesion synthesis."""

    def __init__(self, latent_dim: int = 128, cond_dim: int = 3, w_dim: int = 512,
                 resolution: int = 1024, channel_multiplier: float = 1.0,
                 map_z_layers: int = 8, map_c_layers: int = 4):
        super().__init__()
        self.generator = PsoriasisGenerator(
            latent_dim, cond_dim, w_dim, resolution, channel_multiplier,
            map_z_layers, map_c_layers,
        )
        self.discriminator = ConditionalDiscriminator(
            resolution, cond_dim, channel_multiplier, w_dim
        )
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim

    def sample_latent(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.randn(batch, self.latent_dim, device=device)

    def sample_condition(self, batch: int, device: torch.device) -> torch.Tensor:
        # conditions live in [0, 1] (raw E/S/I divided by 4)
        return torch.rand(batch, self.cond_dim, device=device)

    @torch.no_grad()
    def generate(self, c: torch.Tensor, z: Optional[torch.Tensor] = None,
                 device: Optional[torch.device] = None) -> torch.Tensor:
        """Generate images conditioned on ``c`` (shape (N, 3) in [0, 1])."""
        if device is None:
            device = next(self.generator.parameters()).device
        c = c.to(device)
        if z is None:
            z = self.sample_latent(c.size(0), device)
        return self.generator(z, c)


def build_psoriasis_gan(cfg) -> PsoriasisGAN:
    """Construct Psoriasis-GAN from a :class:`~psoriasis.config.GANConfig`."""
    return PsoriasisGAN(
        latent_dim=cfg.latent_dim,
        cond_dim=cfg.cond_dim,
        w_dim=cfg.w_dim,
        resolution=cfg.resolution,
        channel_multiplier=cfg.channel_multiplier,
        map_z_layers=cfg.map_z_layers,
        map_c_layers=cfg.map_c_layers,
    )
