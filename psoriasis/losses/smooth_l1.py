"""Smooth L1 and multi-task losses (manuscript Eq. 5 & Eq. 6).

Eq. 5 (Fast R-CNN style Smooth L1, generalized threshold ``beta``)::

            { 0.5 * (y - y_hat)^2          if |y - y_hat| < beta
    L =     {
            { |y - y_hat| - 0.5 * beta     otherwise

Note: this is the *un-normalized* quadratic branch (no ``/ beta``), matching
the manuscript exactly and reducing to Fast R-CNN Smooth L1 when ``beta = 1``.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from psoriasis import TASK_NAMES


def smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Element-wise Smooth L1 loss (Eq. 5), reduced by mean over all elements."""
    diff = pred - target
    abs_diff = diff.abs()
    loss = torch.where(
        abs_diff < beta,
        0.5 * diff * diff,
        abs_diff - 0.5 * beta,
    )
    return loss.mean()


class SmoothL1Loss(nn.Module):
    """Module wrapper around :func:`smooth_l1_loss`."""

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = float(beta)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return smooth_l1_loss(pred, target, self.beta)


def multitask_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: Optional[Sequence[float]] = None,
    beta: float = 1.0,
) -> torch.Tensor:
    """Weighted sum of per-task Smooth L1 losses (Eq. 6).

    ``pred`` and ``target`` have shape (N, 3) with columns [E, S, I].
    ``weights`` defaults to equal weights (1.0 each), as confirmed by ablation.
    """
    if weights is None:
        weights = [1.0] * pred.shape[-1]
    weights = torch.tensor(weights, dtype=pred.dtype, device=pred.device)
    total = torch.zeros((), device=pred.device, dtype=pred.dtype)
    for t in range(pred.shape[-1]):
        total = total + weights[t] * smooth_l1_loss(pred[:, t], target[:, t], beta)
    return total
