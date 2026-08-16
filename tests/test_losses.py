"""Tests for the loss functions."""

from __future__ import annotations

import torch

from psoriasis.losses import (
    generator_loss,
    gradient_penalty,
    multitask_loss,
    smooth_l1_loss,
    wgan_gp_losses,
)


def test_smooth_l1_quadratic():
    # |diff| = 0.5 < beta=1 -> 0.5 * 0.25 = 0.125
    pred = torch.tensor([0.5])
    tgt = torch.tensor([0.0])
    assert abs(smooth_l1_loss(pred, tgt, beta=1.0).item() - 0.125) < 1e-6


def test_smooth_l1_linear():
    # |diff| = 2.0 >= beta=1 -> |2| - 0.5 = 1.5
    pred = torch.tensor([2.0])
    tgt = torch.tensor([0.0])
    assert abs(smooth_l1_loss(pred, tgt, beta=1.0).item() - 1.5) < 1e-6


def test_smooth_l1_zero():
    assert smooth_l1_loss(torch.zeros(4), torch.zeros(4)).item() == 0.0


def test_multitask_equal_weights():
    pred = torch.tensor([[1.0, 2.0, 3.0]])
    tgt = torch.tensor([[1.5, 2.0, 2.5]])
    # per-task smooth_l1: E=0.125, S=0, I=0.125 -> sum = 0.25
    assert abs(multitask_loss(pred, tgt, weights=[1, 1, 1], beta=1.0).item() - 0.25) < 1e-6


def test_wgan_gp_losses_shapes():
    class _D(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Conv2d(3, 1, 1)

        def forward(self, x, c):
            return self.net(x).flatten(1).mean(dim=1, keepdim=True)

    d = _D()
    real = torch.rand(4, 3, 8, 8)
    fake = torch.rand(4, 3, 8, 8)
    c = torch.rand(4, 3)
    d_loss, g_loss, gp = wgan_gp_losses(d, real, fake, c)
    assert d_loss.shape == ()
    assert g_loss.shape == ()
    assert gp.shape == ()
    assert torch.isfinite(d_loss) and torch.isfinite(g_loss) and torch.isfinite(gp)


def test_gradient_penalty_zero_for_constant():
    """A critic with zero gradient -> GP == lambda * 1."""
    class _ConstD(torch.nn.Module):
        def forward(self, x, c):
            # depends on x but with vanishing gradient (x * 0)
            return (x * 0.0).flatten(1).mean(dim=1, keepdim=True)

    d = _ConstD()
    gp = gradient_penalty(d, torch.rand(2, 3, 4, 4), torch.rand(2, 3, 4, 4),
                          torch.rand(2, 3), lambda_gp=10.0)
    assert abs(gp.item() - 10.0) < 1e-4
