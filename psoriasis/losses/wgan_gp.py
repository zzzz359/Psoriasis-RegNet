"""WGAN-GP losses (manuscript Eq. 10 & Eq. 11).

The adversarial objective is::

    min_G max_D  E[D(x|c)] - E[D(G(z|c)|c)]  +  lambda_gp * L_gp

with the gradient penalty::

    L_gp = E[ (||grad_x_hat D(x_hat|c)||_2 - 1)^2 ]

where ``x_hat = alpha * x + (1 - alpha) * G(z|c)`` and ``alpha ~ U(0,1)``.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def critic_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Wasserstein critic loss to *minimize*:
    ``- (E[D(x)] - E[D(G(z))]) = E[D(G(z))] - E[D(x)]``.
    """
    return d_fake.mean() - d_real.mean()


def generator_loss(d_fake: torch.Tensor) -> torch.Tensor:
    """Generator loss to minimize: ``-E[D(G(z))]``."""
    return -d_fake.mean()


def gradient_penalty(
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    condition: torch.Tensor,
    lambda_gp: float = 10.0,
) -> torch.Tensor:
    """Compute the WGAN-GP gradient penalty term (Eq. 11).

    ``discriminator`` must accept ``(image, condition)`` and return a (N, 1)
    critic score.  The returned tensor already includes the ``lambda_gp`` scale.
    """
    batch = real.size(0)
    alpha = torch.rand(batch, 1, 1, 1, device=real.device, dtype=real.dtype)
    interpolated = alpha * real + (1.0 - alpha) * fake
    interpolated = interpolated.requires_grad_(True)

    d_interp = discriminator(interpolated, condition)

    grads = torch.autograd.grad(
        outputs=d_interp,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad_norm = grads.view(batch, -1).norm(2, dim=1)
    penalty = ((grad_norm - 1.0) ** 2).mean()
    return lambda_gp * penalty


def wgan_gp_losses(
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    condition: torch.Tensor,
    lambda_gp: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(d_loss, g_loss, gp_term)`` for one WGAN-GP step."""
    d_real = discriminator(real, condition)
    d_fake = discriminator(fake, condition)
    gp = gradient_penalty(discriminator, real, fake, condition, lambda_gp)
    d_loss = critic_loss(d_real, d_fake) + gp
    g_loss = generator_loss(d_fake)
    return d_loss, g_loss, gp
