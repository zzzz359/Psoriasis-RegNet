"""Psoriasis-GAN training (WGAN-GP, manuscript §3.3c & §4.2).

Follows the StyleGAN2-ADA training convention of tracking progress in *kimg*
(thousands of real images shown).  The manuscript trains for 25,000 kimg at
1024x1024; the config's ``total_kimg`` is fully configurable so small-scale
runs (e.g. 64x64) converge quickly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

from psoriasis import PASI_MAX_SCORE
from psoriasis.config import Config, resolve_device
from psoriasis.losses import wgan_gp_losses
from psoriasis.models.gan import PsoriasisGAN
from psoriasis.utils import ensure_dir, get_logger, save_checkpoint


def denormalize_tanh(img: torch.Tensor) -> torch.Tensor:
    """Convert StyleGAN2 output in [-1, 1] to [0, 1]."""
    return (img + 1.0) / 2.0


def _save_sample_grid(
    gan: PsoriasisGAN, z: torch.Tensor, c: torch.Tensor, path: Path
) -> None:
    gan.eval()
    with torch.no_grad():
        images = gan.generator(z, c)
    grid = torchvision.utils.make_grid(denormalize_tanh(images), nrow=4)
    torchvision.utils.save_image(grid, path)


def _fixed_real_buffer(loader: DataLoader, max_images: int = 1024) -> torch.Tensor:
    """Cache a fixed set of real (normalized [-1,1]) images for FID reference."""
    imgs = []
    for batch in loader:
        imgs.append(batch["image"])
        if sum(b.size(0) for b in imgs) >= max_images:
            break
    buf = torch.cat(imgs, dim=0)[:max_images]
    return buf


@torch.no_grad()
def _compute_fid_safe(gan: PsoriasisGAN, real_buffer: torch.Tensor,
                      n_gen: int, batch: int, device: torch.device) -> Optional[float]:
    """Compute FID; returns None if Inception-V3 is not available."""
    try:
        from psoriasis.metrics import compute_fid

        z = gan.sample_latent(batch, device)
        c = gan.sample_condition(batch, device)
        gen = denormalize_tanh(gan.generator(z, c))  # [0, 1]
        real = denormalize_tanh(real_buffer[:n_gen].to(device))
        return compute_fid(real, gen)
    except Exception as exc:  # noqa: BLE001 — Inception-V3 not available
        get_logger().warning(f"FID computation not performed ({exc})")
        return None


def train_gan(
    gan: PsoriasisGAN,
    train_loader: DataLoader,
    cfg: Config,
    out_dir: str | Path,
    logger=None,
    fid_reference_loader: Optional[DataLoader] = None,
) -> Dict[str, object]:
    """Train Psoriasis-GAN with WGAN-GP. Returns best checkpoint + history."""
    logger = logger or get_logger()
    device = torch.device(resolve_device(cfg.train.device))
    out_dir = ensure_dir(out_dir)
    gan = gan.to(device)

    gc = cfg.gan
    opt_g = torch.optim.Adam(gan.generator.parameters(), lr=gc.lr_g, betas=tuple(gc.betas))
    opt_d = torch.optim.Adam(gan.discriminator.parameters(), lr=gc.lr_d, betas=tuple(gc.betas))

    images_per_kimg = 1000
    total_steps = int(gc.total_kimg * images_per_kimg / gc.batch_size)
    logger.info(
        f"Training Psoriasis-GAN for {gc.total_kimg} kimg "
        f"({total_steps} generator steps, n_critic={gc.n_critic}) at "
        f"{gc.resolution}x{gc.resolution} on {device}"
    )

    real_buffer = _fixed_real_buffer(fid_reference_loader or train_loader, 1024).to(device)
    history: List[Dict[str, float]] = []
    best_fid = float("inf")
    best_path = out_dir / "psoriasis_gan_best.pt"
    global_step = 0

    # persistent iterator so we do not re-build the DataLoader every step
    data_iter = iter(train_loader)

    def next_batch():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            return next(data_iter)

    pbar = tqdm(range(total_steps), desc="GAN training (steps)")
    for step in pbar:
        # -- discriminator (critic) updates ----------------------------------
        for _ in range(gc.n_critic):
            batch = next_batch()
            real = batch["image"].to(device)
            # condition c = E/S/I in [0, 1]
            c = (batch["target"].to(device)) / PASI_MAX_SCORE
            z = gan.sample_latent(real.size(0), device)
            fake = gan.generator(z, c)

            opt_d.zero_grad()
            d_loss, _, gp = wgan_gp_losses(
                gan.discriminator, real, fake, c, lambda_gp=gc.gp_lambda
            )
            d_loss.backward()
            opt_d.step()

        # -- generator update --------------------------------------------------
        batch = next_batch()
        real = batch["image"].to(device)
        c = (batch["target"].to(device)) / PASI_MAX_SCORE
        z = gan.sample_latent(real.size(0), device)

        opt_g.zero_grad()
        fake = gan.generator(z, c)
        g_loss = -gan.discriminator(fake, c).mean()
        g_loss.backward()
        opt_g.step()

        global_step += 1
        kimg = global_step * gc.batch_size / images_per_kimg

        entry = {"step": global_step, "kimg": round(kimg, 1),
                 "d_loss": float(d_loss.item()), "g_loss": float(g_loss.item())}
        history.append(entry)
        pbar.set_postfix(kimg=f"{kimg:.1f}", d=f"{d_loss.item():.3f}",
                         g=f"{g_loss.item():.3f}")

        if global_step % 50 == 0:
            logger.info(
                f"step {global_step}/{total_steps} | kimg {kimg:.1f} | "
                f"D {d_loss.item():.4f} | G {g_loss.item():.4f}"
            )

        # periodic samples + FID
        if gc.sample_interval_kimg and global_step % max(1, int(gc.sample_interval_kimg * images_per_kimg / gc.batch_size)) == 0:
            _save_sample_grid(
                gan, gan.sample_latent(16, device), gan.sample_condition(16, device),
                out_dir / f"sample_step{global_step:06d}.png",
            )

        if (gc.fid_interval_kimg
                and global_step % max(1, int(gc.fid_interval_kimg * images_per_kimg / gc.batch_size)) == 0):
            fid = _compute_fid_safe(gan, real_buffer, n_gen=min(256, real_buffer.size(0)),
                                    batch=gc.batch_size, device=device)
            if fid is not None:
                logger.info(f"step {global_step} | FID {fid:.2f}")
                if fid < best_fid:
                    best_fid = fid
                    save_checkpoint(best_path, gan.generator, opt_g, extra={"fid": fid})

    # final checkpoint
    final_path = out_dir / "psoriasis_gan_final.pt"
    save_checkpoint(final_path, gan.generator, opt_g, extra={"history": history})
    logger.info(f"GAN training done. Final checkpoint: {final_path}")
    return {"final_checkpoint": str(final_path), "best_checkpoint": str(best_path),
            "best_fid": best_fid, "history": history}
