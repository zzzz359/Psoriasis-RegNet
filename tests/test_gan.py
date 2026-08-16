"""Tests for Psoriasis-GAN (StyleGAN2-ADA) at small resolutions."""

from __future__ import annotations

import torch

from psoriasis.losses import wgan_gp_losses
from psoriasis.models.gan import build_psoriasis_gan
from psoriasis.config import load_config


def _small_gan(resolution=32, mult=0.25):
    cfg = load_config()
    cfg.gan.resolution = resolution
    cfg.gan.channel_multiplier = mult
    return build_psoriasis_gan(cfg.gan)


def test_generator_output_shape():
    gan = _small_gan()
    z = gan.sample_latent(4, torch.device("cpu"))
    c = gan.sample_condition(4, torch.device("cpu"))
    img = gan.generator(z, c)
    assert img.shape == (4, 3, 32, 32)


def test_discriminator_output_shape():
    gan = _small_gan()
    c = gan.sample_condition(4, torch.device("cpu"))
    d = gan.discriminator(torch.rand(4, 3, 32, 32), c)
    assert d.shape == (4, 1)


def test_wgan_gp_losses_finite():
    gan = _small_gan()
    c = gan.sample_condition(4, torch.device("cpu"))
    z = gan.sample_latent(4, torch.device("cpu"))
    real = torch.rand(4, 3, 32, 32)
    fake = gan.generator(z, c)
    d_loss, g_loss, gp = wgan_gp_losses(gan.discriminator, real, fake, c)
    for v in (d_loss, g_loss, gp):
        assert torch.isfinite(v)


def test_conditional_style_fusion():
    """Different conditions must produce different styles (mapping network)."""
    gan = _small_gan()
    z = torch.zeros(2, gan.latent_dim)
    c0 = torch.zeros(2, gan.cond_dim)
    c1 = torch.ones(2, gan.cond_dim)
    w0 = gan.generator.get_style(z, c0)
    w1 = gan.generator.get_style(z, c1)
    assert not torch.allclose(w0, w1)


def test_resolution_power_of_two_enforced():
    import pytest

    from psoriasis.models.gan.generator import SynthesisNetwork

    with pytest.raises(ValueError):
        SynthesisNetwork(w_dim=64, resolution=100)
