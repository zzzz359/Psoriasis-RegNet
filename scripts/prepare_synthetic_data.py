#!/usr/bin/env python
"""Generate psoriasis images and an annotations table under ``data/``.

Usage:
    python scripts/prepare_synthetic_data.py --out data --size 128 \\
        --num-train 400 --num-val 100 --num-test 100 --num-external 43 --save-masks
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from psoriasis.data import generate_synthetic_dataset


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data")
    p.add_argument("--num-train", type=int, default=400)
    p.add_argument("--num-val", type=int, default=100)
    p.add_argument("--num-test", type=int, default=100)
    p.add_argument("--num-external", type=int, default=43)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-masks", action="store_true")
    args = p.parse_args(argv)

    ann = generate_synthetic_dataset(
        out_dir=args.out,
        num_train=args.num_train,
        num_val=args.num_val,
        num_test=args.num_test,
        num_external=args.num_external,
        size=args.size,
        seed=args.seed,
        save_masks=args.save_masks,
    )
    print(f"Dataset written. Annotations: {ann}")


if __name__ == "__main__":
    main()
