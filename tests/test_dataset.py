"""Tests for the PsoriasisDataset and loaders."""

from __future__ import annotations

import torch

from psoriasis import NUM_TASKS
from psoriasis.data import PsoriasisDataset, build_loaders


def test_dataset_shapes_and_splits(tiny_dataset):
    ds = PsoriasisDataset(tiny_dataset, split="train", image_size=48, score_scale=1.0)
    sample = ds[0]
    assert sample["image"].shape == (3, 48, 48)
    assert sample["target"].shape == (NUM_TASKS,)
    # raw scores in [0, 4]
    assert torch.all(sample["target"] >= 0.0) and torch.all(sample["target"] <= 4.0)

    # splits are respected
    assert len(PsoriasisDataset(tiny_dataset, split="external", image_size=48)) == 5


def test_dataset_mask(tiny_dataset):
    ds = PsoriasisDataset(tiny_dataset, split="train", image_size=48, return_mask=True)
    sample = ds[0]
    assert "mask" in sample
    assert sample["mask"].shape == (1, 48, 48)


def test_dataset_tanh_norm(tiny_dataset):
    ds = PsoriasisDataset(tiny_dataset, split="train", image_size=48, norm="tanh")
    img = ds[0]["image"]
    # tanh-normalized images are in roughly [-1, 1]
    assert img.min() >= -1.01 and img.max() <= 1.01


def test_build_loaders(tiny_dataset):
    train, val = build_loaders(tiny_dataset, image_size=48, batch_size=4, num_workers=0)
    batch = next(iter(train))
    assert batch["image"].shape[0] == 4
    assert batch["target"].shape == (4, NUM_TASKS)
    assert len(val) > 0
