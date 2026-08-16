"""End-to-end smoke tests: train -> evaluate -> (brief) GAN training."""

from __future__ import annotations

import torch

from psoriasis.config import Config
from psoriasis.data import build_loaders
from psoriasis.engine import evaluate_split, train_regressor, train_gan
from psoriasis.models import PsoriasisRegNet
from psoriasis.models.gan import build_psoriasis_gan


def _small_cfg(out_dir) -> Config:
    cfg = Config()
    cfg.data.image_size = 48
    cfg.data.num_workers = 0
    cfg.optim.epochs = 1
    cfg.optim.batch_size = 4
    cfg.optim.lr = 1e-3
    cfg.regnet.backbone = "resnet18"
    cfg.regnet.pretrained = "none"
    cfg.regnet.head_hidden = 64
    cfg.gan.resolution = 16
    cfg.gan.channel_multiplier = 0.25
    cfg.gan.total_kimg = 0.2
    cfg.gan.batch_size = 4
    cfg.gan.fid_interval_kimg = 0
    cfg.gan.sample_interval_kimg = 0
    cfg.train.out_dir = str(out_dir)
    return cfg


def test_regnet_train_evaluate(tmp_path, tiny_dataset):
    cfg = _small_cfg(tmp_path)
    train_loader, val_loader = build_loaders(
        tiny_dataset, image_size=48, batch_size=4, num_workers=0
    )
    model = PsoriasisRegNet(backbone="resnet18", pretrained="none", head_hidden=64)

    result = train_regressor(model, train_loader, val_loader, cfg, tmp_path,
                             model_name="regnet")
    assert result["best_checkpoint"].endswith("regnet_best.pt")
    assert result["best_val_mae"] < float("inf")

    # evaluate the trained model on the internal test split
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    from psoriasis.utils import load_checkpoint

    load_checkpoint(result["best_checkpoint"], model, map_location="cpu")
    from psoriasis.data import PsoriasisDataset
    from torch.utils.data import DataLoader

    test_ds = PsoriasisDataset(tiny_dataset, split="test", image_size=48)
    test_loader = DataLoader(test_ds, batch_size=4, num_workers=0)
    metrics = evaluate_split(model, test_loader, device)
    assert "avg_mae" in metrics and "avg_pcc" in metrics


def test_gan_train_loop(tmp_path, tiny_dataset):
    cfg = _small_cfg(tmp_path)
    from psoriasis.data import PsoriasisDataset
    from torch.utils.data import DataLoader

    ds = PsoriasisDataset(tiny_dataset, split="train", image_size=16, train=True, norm="tanh")
    loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0, drop_last=True)

    gan = build_psoriasis_gan(cfg.gan)
    result = train_gan(gan, loader, cfg, tmp_path)
    assert result["final_checkpoint"].endswith("psoriasis_gan_final.pt")
