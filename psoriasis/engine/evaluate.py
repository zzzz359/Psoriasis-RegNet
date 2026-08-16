"""Evaluation: MAE/PCC on splits, external validation, subtype analysis, FID."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from psoriasis import PASI_MAX_SCORE, TASK_NAMES
from psoriasis.metrics import compute_fid, regression_metrics
from psoriasis.utils import get_logger


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device,
    task_index: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (pred, target) tensors over a loader."""
    model.eval()
    preds, targets = [], []
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["target"].to(device)
        out = model(x)
        if task_index is not None:
            out = out[:, task_index : task_index + 1]
            y = y[:, task_index : task_index + 1]
        preds.append(out.cpu())
        targets.append(y.cpu())
    return torch.cat(preds, 0), torch.cat(targets, 0)


def evaluate_split(
    model: nn.Module, loader: DataLoader, device: torch.device,
    task_index: Optional[int] = None,
) -> Dict[str, float]:
    """MAE/PCC metrics for a single split (internal test or external)."""
    pred, tgt = predict(model, loader, device, task_index)
    names = [TASK_NAMES[task_index]] if task_index is not None else TASK_NAMES
    return regression_metrics(pred, tgt, names=names)


def evaluate_external(model: nn.Module, loader: DataLoader,
                      device: torch.device) -> Dict[str, float]:
    """External-validation metrics (identical to :func:`evaluate_split`)."""
    return evaluate_split(model, loader, device)


def subtype_mae(
    model: nn.Module, loader: DataLoader, device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Subtype-stratified MAE (manuscript Table 8).

    Requires a ``subtype`` column on the underlying dataset's annotation table.
    Returns ``{subtype: {mae_E, mae_S, mae_I, avg_mae, n}}``.
    """
    ds = loader.dataset
    if "subtype" not in ds.df.columns:
        get_logger().warning("No 'subtype' column in annotations; no subtype analysis available.")
        return {}

    model.eval()
    # collect predictions indexed by dataset row order (loader is unshuffled)
    pred, tgt = predict(model, loader, device)
    rows = ds.df.iloc[list(range(len(pred)))]
    subtypes = rows["subtype"].tolist()

    out: Dict[str, Dict[str, float]] = {}
    for st in sorted(set(subtypes)):
        idx = [i for i, s in enumerate(subtypes) if s == st]
        m = regression_metrics(pred[idx], tgt[idx], names=TASK_NAMES)
        m["n"] = float(len(idx))
        out[st] = m
    return out


def compute_fid_from_loaders(
    real_loader: DataLoader,
    generate_fn,
    device: torch.device,
    n_images: int = 256,
    batch_size: int = 16,
) -> Optional[float]:
    """FID between real loader images and ``generate_fn(batch)`` outputs.

    ``generate_fn(batch)`` must return a (batch, 3, H, W) tensor in [0, 1].
    """
    try:
        real = []
        for batch in real_loader:
            real.append((batch["image"] + 1.0) / 2.0)  # tanh -> [0, 1]
            if sum(b.size(0) for b in real) >= n_images:
                break
        real = torch.cat(real)[:n_images].to(device)

        gen = []
        with torch.no_grad():
            while sum(b.size(0) for b in gen) < n_images:
                gen.append(generate_fn(batch_size))
        gen = torch.cat(gen)[:n_images].to(device)

        return compute_fid(real, gen)
    except Exception as exc:  # noqa: BLE001 — Inception-V3 not available
        get_logger().warning(f"FID unavailable ({exc})")
        return None
