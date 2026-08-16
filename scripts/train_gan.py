#!/usr/bin/env python
"""Train Psoriasis-GAN (conditional StyleGAN2-ADA with WGAN-GP).

Usage:
    python scripts/train_gan.py --ann data/annotations.csv \\
        --resolution 64 --total-kimg 50 --batch-size 16 --out runs/gan
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from psoriasis.config import Config, load_config
from psoriasis.data import PsoriasisDataset
from psoriasis.engine import train_gan
from psoriasis.models.gan import build_psoriasis_gan
from psoriasis.utils import ensure_dir, get_logger, set_seed, setup_logging
from torch.utils.data import DataLoader


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ann", required=True, help="path to annotations.csv")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default="runs/gan")
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--total-kimg", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--channel-multiplier", type=float, default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config) if args.config else Config()
    if args.resolution:
        cfg.gan.resolution = args.resolution
    if args.total_kimg:
        cfg.gan.total_kimg = args.total_kimg
    if args.batch_size:
        cfg.gan.batch_size = args.batch_size
    if args.channel_multiplier is not None:
        cfg.gan.channel_multiplier = args.channel_multiplier

    set_seed(cfg.train.seed)
    logger = setup_logging(log_file=Path(args.out) / "train.log")
    out_dir = ensure_dir(args.out)

    # GAN uses images normalized to [-1, 1] and conditions in [0, 1]
    ds = PsoriasisDataset(
        ann_file=args.ann, split="train", image_size=cfg.gan.resolution,
        train=True, score_scale=1.0, norm="tanh",
    )
    loader = DataLoader(ds, batch_size=cfg.gan.batch_size, shuffle=True,
                        num_workers=cfg.data.num_workers, drop_last=True)

    gan = build_psoriasis_gan(cfg.gan)
    train_gan(gan, loader, cfg, out_dir, logger=logger)


if __name__ == "__main__":
    main()
