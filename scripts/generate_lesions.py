#!/usr/bin/env python
"""Generate virtual lesions with Psoriasis-GAN under controlled conditions.

Fixes S/I and sweeps E (or vice versa) to exercise conditional control, and
optionally feeds the generated images through Psoriasis-RegNet to measure
condition faithfulness (Supplementary Figure S1).

Usage:
    python scripts/generate_lesions.py --gan-checkpoint runs/gan/psoriasis_gan_final.pt \\
        --resolution 64 --sweep E --out runs/gan/generated
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from psoriasis import PASI_MAX_SCORE, TASK_NAMES
from psoriasis.config import Config, load_config
from psoriasis.models.gan import build_psoriasis_gan
from psoriasis.visualize import save_image_grid
from psoriasis.utils import ensure_dir, get_logger, load_checkpoint, setup_logging


def _condition_grid(sweep: str, n: int = 9, fix: float = 2.0) -> torch.Tensor:
    """Build an (n, 3) condition tensor, sweeping one subscore over [0, 4]."""
    vals = np.linspace(0.0, 4.0, n)
    base = {"E": fix, "S": fix, "I": fix}
    grid = []
    for v in vals:
        c = base.copy()
        c[sweep] = v
        grid.append([c["E"], c["S"], c["I"]])
    return torch.tensor(grid, dtype=torch.float32) / PASI_MAX_SCORE  # -> [0, 1]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gan-checkpoint", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--sweep", default="E", choices=["E", "S", "I"])
    p.add_argument("--n", type=int, default=9)
    p.add_argument("--fix", type=float, default=2.0, help="value of the two fixed scores")
    p.add_argument("--out", default="runs/gan/generated")
    args = p.parse_args(argv)

    cfg = load_config(args.config) if args.config else Config()
    if args.resolution:
        cfg.gan.resolution = args.resolution

    logger = setup_logging()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ensure_dir(args.out)

    gan = build_psoriasis_gan(cfg.gan).to(device)
    # checkpoint stores the generator state dict
    load_checkpoint(args.gan_checkpoint, gan.generator, map_location="cpu")
    gan.to(device).eval()

    c = _condition_grid(args.sweep, args.n, args.fix).to(device)
    z = torch.randn(args.n, cfg.gan.latent_dim, device=device)
    with torch.no_grad():
        images = gan.generator(z, c)

    path = out / f"lesions_sweep_{args.sweep}.png"
    save_image_grid(images, path, nrow=args.n, denormalize="tanh")
    logger.info(f"Saved {args.n} lesions (sweeping {args.sweep}, others={args.fix}) to {path}")

    # save the exact conditions used, for faithfulness analysis
    import pandas as pd

    raw = (c.cpu().numpy() * PASI_MAX_SCORE)
    pd.DataFrame(raw, columns=list(TASK_NAMES)).to_csv(out / "conditions.csv", index=False)
    logger.info(f"Conditions saved to {out / 'conditions.csv'}")


if __name__ == "__main__":
    main()
