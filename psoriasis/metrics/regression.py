"""Regression metrics — MAE (Eq. 7) and PCC (Eq. 8)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

from psoriasis import TASK_NAMES


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute error per column, shape (C,) for inputs (N, C)."""
    return (pred - target).abs().mean(dim=0)


def pearson_corr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Pearson correlation coefficient per column, shape (C,)."""
    p = pred - pred.mean(dim=0, keepdim=True)
    t = target - target.mean(dim=0, keepdim=True)
    cov = (p * t).sum(dim=0)
    std = (p.norm(2, dim=0) * t.norm(2, dim=0)) + eps
    return cov / std


def regression_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    names: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Return per-task MAE/PCC plus averages as a flat dict.

    Keys are e.g. ``mae_E``, ``pcc_S``, ``avg_mae``, ``avg_pcc``.
    """
    names = names or TASK_NAMES
    pred = torch.as_tensor(pred, dtype=torch.float32)
    target = torch.as_tensor(target, dtype=torch.float32)
    m = mae(pred, target).detach().cpu().numpy()
    p = pearson_corr(pred, target).detach().cpu().numpy()

    out: Dict[str, float] = {}
    for i, name in enumerate(names):
        out[f"mae_{name}"] = float(m[i])
        out[f"pcc_{name}"] = float(p[i])
    out["avg_mae"] = float(m.mean())
    out["avg_pcc"] = float(p.mean())
    return out
