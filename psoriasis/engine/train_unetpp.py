"""Two-stage-style training for the U-Net++ + regression baseline.

The manuscript's "Segmentation + Regression" baseline (Table 3, ref [34])
first segments lesions with U-Net++, then regresses E/S/I from the mask.  We
train this jointly in a single loop: the segmentor is supervised with a
BCE+Dice loss against ground-truth masks, while the regressor is trained with
the multi-task Smooth-L1 loss using the ground-truth mask as input (teacher
forcing).  At evaluation time the model uses its *predicted* mask.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from psoriasis import TASK_NAMES
from psoriasis.config import Config, resolve_device
from psoriasis.engine.train_regnet import _build_optimizer, _build_scheduler, evaluate_regressor
from psoriasis.losses import bce_dice_loss, multitask_loss
from psoriasis.utils import ensure_dir, get_logger, save_checkpoint


def train_unetpp_regressor(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    out_dir: str | Path,
    model_name: str = "unetpp",
    logger=None,
) -> Dict[str, object]:
    """Train a U-Net++ + regression model (requires loaders with masks)."""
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

    logger.info(f"Training {model_name} (segmentation + regression) on {device}")

    for epoch in range(1, num_epochs + 1):
        model.train()
        running = 0.0
        n = 0
        t0 = time.time()
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False):
            x = batch["image"].to(device)
            y = batch["target"].to(device)
            if "mask" not in batch:
                raise ValueError("train_unetpp_regressor requires loaders built with return_mask=True")
            mask = batch["mask"].to(device)

            optimizer.zero_grad()
            pred_mask = model.segmentor(x)
            seg_loss = bce_dice_loss(pred_mask, mask)
            # teacher-forced regression from the ground-truth mask
            pred = model(x, mask=mask)
            reg_loss = multitask_loss(pred, y, weights=weights, beta=beta)
            loss = seg_loss + reg_loss
            loss.backward()
            optimizer.step()

            running += loss.item()
            n += 1

        if scheduler is not None:
            scheduler.step()

        val_metrics = evaluate_regressor(model, val_loader, device)
        val_mae = val_metrics["avg_mae"]
        history.append({"epoch": epoch, "train_loss": running / max(1, n),
                        "val_mae": val_mae, **val_metrics})
        logger.info(f"[{model_name}] epoch {epoch}/{num_epochs} | loss {running/max(1,n):.4f} "
                    f"| val_mae {val_mae:.4f} | ({time.time()-t0:.1f}s)")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            save_checkpoint(best_path, model, optimizer, epoch, {"val_mae": val_mae})

    logger.info(f"Done. Best val_mae={best_val_mae:.4f}")
    return {"best_checkpoint": str(best_path), "best_val_mae": best_val_mae, "history": history}
