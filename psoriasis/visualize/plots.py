"""Matplotlib figures used in the manuscript (Fig 2-4, Fig S1)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision

from psoriasis import TASK_NAMES
from psoriasis.utils import ensure_dir


def _default_style():
    plt.rcParams.update(
        {"figure.dpi": 110, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3}
    )


def plot_learning_curves(history: Sequence[Dict], out_path: str | Path) -> None:
    """Train loss + validation MAE across epochs."""
    _default_style()
    epochs = [h["epoch"] for h in history]
    train_loss = [h.get("train_loss", float("nan")) for h in history]
    val_mae = [h.get("val_mae", h.get("avg_mae", float("nan"))) for h in history]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(epochs, train_loss, "tab:blue", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(epochs, val_mae, "tab:red", label="val MAE")
    ax2.set_ylabel("MAE", color="tab:red")

    fig.tight_layout()
    ensure_dir(Path(out_path).parent)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_regression_scatter(
    pred: np.ndarray,
    target: np.ndarray,
    out_path: str | Path,
    names: Optional[Sequence[str]] = None,
    score_range: tuple = (0.0, 4.0),
) -> None:
    """Predicted-vs-ground-truth scatter per subscore (Fig S1 style)."""
    _default_style()
    names = names or TASK_NAMES
    n = pred.shape[1]
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
    for i, ax in enumerate(axes[0]):
        p, t = pred[:, i], target[:, i]
        # add jitter for visibility of discrete scores
        p = p + np.random.uniform(-0.08, 0.08, p.shape)
        t = t + np.random.uniform(-0.08, 0.08, t.shape)
        ax.scatter(t, p, s=12, alpha=0.5)
        ax.plot(score_range, score_range, "k--", lw=1)
        r = np.corrcoef(p, t)[0, 1] if len(p) > 1 else 0.0
        ax.set_title(f"{names[i]} (r={r:.2f})")
        ax.set_xlabel("ground truth")
        ax.set_ylabel("prediction")
        ax.set_xlim(score_range)
        ax.set_ylim(score_range)
    fig.tight_layout()
    ensure_dir(Path(out_path).parent)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(
    results: Dict[str, Dict[str, float]],
    metric: str = "avg_mae",
    out_path: str | Path = "runs/model_comparison.png",
) -> None:
    """Bar chart comparing models on a single metric (Fig 2 style)."""
    _default_style()
    names = list(results.keys())
    values = [results[n][metric] for n in names]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, values, color="tab:blue")
    ax.set_ylabel(metric)
    ax.set_xticklabels(names, rotation=30, ha="right")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
    fig.tight_layout()
    ensure_dir(Path(out_path).parent)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_image_grid(
    images: torch.Tensor,
    out_path: str | Path,
    nrow: int = 4,
    denormalize: str = "tanh",
) -> None:
    """Save a grid of images.

    ``denormalize``: 'tanh' for [-1,1] -> [0,1], 'imagenet' to undo ImageNet
    normalization, or None for images already in [0,1].
    """
    images = images.detach().cpu()
    if denormalize == "tanh":
        images = (images + 1.0) / 2.0
    elif denormalize == "imagenet":
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        images = images * std + mean
    images = torch.clamp(images, 0.0, 1.0)
    grid = torchvision.utils.make_grid(images, nrow=nrow)
    ensure_dir(Path(out_path).parent)
    torchvision.utils.save_image(grid, out_path)


def plot_condition_faithfulness(
    conditions: np.ndarray,
    predictions: np.ndarray,
    out_path: str | Path,
    names: Optional[Sequence[str]] = None,
) -> None:
    """Scatter of input condition vs RegNet-predicted score (Fig S1)."""
    plot_regression_scatter(predictions, conditions, out_path, names=names)
