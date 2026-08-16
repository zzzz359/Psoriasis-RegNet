"""Training & evaluation loops for Psoriasis-RegNet and its baselines.

Training follows the manuscript §4.2: AdamW, initial LR 1e-4, cosine annealing,
100 epochs, batch size 32, checkpoint saved at the lowest validation MAE.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from psoriasis import NUM_TASKS, TASK_NAMES
from psoriasis.config import Config, resolve_device
from psoriasis.losses import multitask_loss, smooth_l1_loss
from psoriasis.metrics import regression_metrics
from psoriasis.utils import ensure_dir, get_logger, save_checkpoint


def _build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg.optim.lr,
        betas=tuple(cfg.optim.betas),
        weight_decay=cfg.optim.weight_decay,
    )


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg: Config):
    if cfg.optim.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.optim.epochs)
        )
    if cfg.optim.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    return None


@torch.no_grad()
def evaluate_regressor(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    task_index: Optional[int] = None,
) -> Dict[str, float]:
    """Aggregate predictions/targets over a loader and return MAE/PCC metrics."""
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
    pred = torch.cat(preds, dim=0)
    tgt = torch.cat(targets, dim=0)
    names = [TASK_NAMES[task_index]] if task_index is not None else TASK_NAMES
    return regression_metrics(pred, tgt, names=names)


def train_regressor(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    out_dir: str | Path,
    task_index: Optional[int] = None,
    model_name: str = "regnet",
    logger=None,
) -> Dict[str, object]:
    """Train a regression model (single-task if ``task_index`` is given).

    Returns a dict with the best checkpoint path and the training history.
    """
    logger = logger or get_logger()
    device = torch.device(resolve_device(cfg.train.device))
    out_dir = ensure_dir(out_dir)
    model = model.to(device)

    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    num_epochs = cfg.train.num_epochs or cfg.optim.epochs
    beta = cfg.regnet.smooth_l1_beta
    weights = [cfg.regnet.loss_weights[n] for n in TASK_NAMES]

    best_val_mae = float("inf")
    best_path = out_dir / f"{model_name}_best.pt"
    history: List[Dict[str, float]] = []

    logger.info(
        f"Training {model_name} ({'single-task ' + TASK_NAMES[task_index] if task_index is not None else 'multi-task'}) "
        f"for {num_epochs} epochs on {device}"
    )

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False)
        for batch in pbar:
            x = batch["image"].to(device)
            y = batch["target"].to(device)

            optimizer.zero_grad()
            pred = model(x)

            if task_index is not None:
                loss = smooth_l1_loss(pred[:, 0], y[:, task_index], beta)
            else:
                loss = multitask_loss(pred, y, weights=weights, beta=beta)

            loss.backward()
            if cfg.optim.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1
            if cfg.train.log_interval and n_batches % cfg.train.log_interval == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(1, n_batches)
        val_metrics = evaluate_regressor(model, val_loader, device, task_index)
        val_mae = val_metrics.get("avg_mae", val_metrics.get(f"mae_{TASK_NAMES[task_index or 0]}"))

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_mae,
                **val_metrics,
            }
        )
        logger.info(
            f"[{model_name}] epoch {epoch:3d}/{num_epochs} | "
            f"train_loss {train_loss:.4f} | val_mae {val_mae:.4f} | "
            f"({time.time() - t0:.1f}s)"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            save_checkpoint(best_path, model, optimizer, epoch, {"val_mae": val_mae})
            logger.info(f"  -> new best checkpoint (val_mae={val_mae:.4f})")

    logger.info(f"Training finished. Best val_mae={best_val_mae:.4f} at {best_path}")
    return {"best_checkpoint": str(best_path), "best_val_mae": best_val_mae, "history": history}
