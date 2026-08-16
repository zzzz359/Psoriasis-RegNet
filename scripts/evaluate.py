#!/usr/bin/env python
"""Evaluate a trained regression model on the internal test + external splits.

Usage:
    python scripts/evaluate.py --model regnet --checkpoint runs/regnet/regnet_best.pt \\
        --ann data/annotations.csv --out runs/regnet/eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from psoriasis import TASK_NAMES
from psoriasis.config import Config, load_config, resolve_device
from psoriasis.data import PsoriasisDataset
from psoriasis.engine import evaluate_split, subtype_mae
from psoriasis.models import build_baseline_model, build_regnet
from psoriasis.utils import ensure_dir, get_logger, load_checkpoint, setup_logging
from torch.utils.data import DataLoader


def _load_model(args, cfg):
    key = (args.model.lower().replace(" ", "").replace("-", "")
           .replace("+", "").replace("_", ""))
    if key == "regnet":
        return build_regnet(cfg.regnet)
    return build_baseline_model(args.model)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="regnet")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--backbone", default=None, help="backbone used at training time")
    p.add_argument("--pretrained", default=None, help="pretraining used at training time")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config) if args.config else Config()
    if args.image_size:
        cfg.data.image_size = args.image_size
    if args.backbone:
        cfg.regnet.backbone = args.backbone
    if args.pretrained:
        cfg.regnet.pretrained = args.pretrained

    logger = setup_logging()
    device = torch.device(resolve_device(cfg.train.device))
    out = ensure_dir(args.out) if args.out else None

    model = _load_model(args, cfg).to(device)
    load_checkpoint(args.checkpoint, model, map_location="cpu")
    logger.info(f"Loaded checkpoint {args.checkpoint}")

    results = {}
    for split in ("test", "external"):
        ds = PsoriasisDataset(args.ann, split=split, image_size=cfg.data.image_size)
        if len(ds) == 0:
            logger.warning(f"Split '{split}' is empty.")
            continue
        loader = DataLoader(ds, batch_size=cfg.optim.batch_size, shuffle=False,
                            num_workers=cfg.data.num_workers)
        metrics = evaluate_split(model, loader, device)
        results[split] = metrics
        logger.info(f"[{split}] MAE/PCC: " + ", ".join(
            f"{k}={v:.3f}" for k, v in metrics.items()))

    # subtype-stratified analysis on the external split (if present)
    ext_ds = PsoriasisDataset(args.ann, split="external", image_size=cfg.data.image_size)
    if len(ext_ds) > 0 and "subtype" in ext_ds.df.columns:
        loader = DataLoader(ext_ds, batch_size=cfg.optim.batch_size, shuffle=False,
                            num_workers=cfg.data.num_workers)
        subtypes = subtype_mae(model, loader, device)
        results["subtype_mae"] = subtypes
        for st, m in subtypes.items():
            logger.info(f"  subtype {st:14s} n={int(m['n'])} avg_mae={m['avg_mae']:.3f}")

    if out is not None:
        (out / "evaluation.json").write_text(json.dumps(results, indent=2))
        logger.info(f"Saved evaluation results to {out / 'evaluation.json'}")
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
