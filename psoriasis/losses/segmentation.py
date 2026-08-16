"""Segmentation losses for the U-Net++ baseline."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_coefficient(pred_logits: torch.Tensor, target: torch.Tensor,
                     eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice coefficient between predicted logits and a binary mask."""
    prob = torch.sigmoid(pred_logits)
    flat_p = prob.view(prob.size(0), -1)
    flat_t = target.view(target.size(0), -1)
    inter = (flat_p * flat_t).sum(dim=1)
    union = flat_p.sum(dim=1) + flat_t.sum(dim=1)
    return (2.0 * inter + eps) / (union + eps)


def bce_dice_loss(pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Combined BCE + (1 - Dice) segmentation loss."""
    bce = F.binary_cross_entropy_with_logits(pred_logits, target)
    dice = dice_coefficient(pred_logits, target).mean()
    return bce + (1.0 - dice)
