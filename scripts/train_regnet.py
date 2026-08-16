#!/usr/bin/env python
"""Train Psoriasis-RegNet or a baseline regressor.

Usage:
    python scripts/train_regnet.py --model regnet --ann data/annotations.csv
    python scripts/train_regnet.py --model efficientnet_b4_mtl --ann ... --epochs 5
    python scripts/train_regnet.py --model unetpp --ann ... --save-masks
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from psoriasis import TASK_NAMES
from psoriasis.config import Config, load_config
from psoriasis.data import build_loaders
from psoriasis.engine import train_regressor, train_unetpp_regressor
from psoriasis.models import UNetPlusPlusRegressor, build_baseline_model, build_regnet
from psoriasis.utils import ensure_dir, get_logger, set_seed, setup_logging


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="regnet",
                   help="'regnet' or a baseline key (vgg16, resnet50, efficientnet_b4, "
                        "efficientnet_b4_mtl, vit_base, unetpp)")
    p.add_argument("--config", default=None, help="optional YAML config")
    p.add_argument("--ann", required=True, help="path to annotations.csv")
    p.add_argument("--out", default="runs/regnet")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--backbone", default=None)
    p.add_argument("--pretrained", default=None)
    p.add_argument("--save-masks", action="store_true",
                   help="include masks in loaders (required for unetpp)")
    args = p.parse_args(argv)

    cfg = load_config(args.config) if args.config else Config()
    if args.epochs:
        cfg.optim.epochs = args.epochs
    if args.batch_size:
        cfg.optim.batch_size = args.batch_size
    if args.image_size:
        cfg.data.image_size = args.image_size
    if args.backbone:
        cfg.regnet.backbone = args.backbone
    if args.pretrained:
        cfg.regnet.pretrained = args.pretrained

    set_seed(cfg.train.seed)
    logger = setup_logging(log_file=Path(args.out) / "train.log")
    out_dir = ensure_dir(args.out)

    image_size = cfg.data.image_size
    train_loader, val_loader = build_loaders(
        ann_file=args.ann,
        image_size=image_size,
        batch_size=cfg.optim.batch_size,
        num_workers=cfg.data.num_workers,
        return_mask=args.save_masks,
    )

    if args.model.strip().lower() == "regnet":
        make = lambda: build_regnet(cfg.regnet)
    else:
        make = lambda: build_baseline_model(args.model)

    model = make()

    if isinstance(model, UNetPlusPlusRegressor):
        result = train_unetpp_regressor(
            model, train_loader, val_loader, cfg, out_dir, model_name="unetpp", logger=logger
        )
    elif getattr(model, "num_tasks", 3) == 1:
        # train three independent single-task models (one per subscore)
        result = {}
        for ti, task in enumerate(TASK_NAMES):
            m = make()
            r = train_regressor(
                m, train_loader, val_loader, cfg, out_dir,
                task_index=ti, model_name=f"{args.model}_{task}", logger=logger,
            )
            result[f"{task}_best_checkpoint"] = r["best_checkpoint"]
            result[f"{task}_best_val_mae"] = r["best_val_mae"]
    else:
        result = train_regressor(
            model, train_loader, val_loader, cfg, out_dir,
            model_name=args.model, logger=logger,
        )

    (Path(args.out) / "train_result.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2)
    )
    logger.info(f"Training complete. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
