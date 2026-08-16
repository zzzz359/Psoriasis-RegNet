"""Tests for model architectures (random init, no downloads)."""

from __future__ import annotations

import numpy as np
import torch

from psoriasis.models import (
    PsoriasisRegNet,
    SingleTaskCNN,
    UNetPlusPlus,
    UNetPlusPlusRegressor,
    RandomForestBaseline,
    build_baseline_model,
)


def test_regnet_forward():
    m = PsoriasisRegNet(backbone="resnet18", pretrained="none", head_hidden=64)
    out = m(torch.randn(2, 3, 96, 96))
    assert out.shape == (2, 3)


def test_regnet_num_tasks():
    assert PsoriasisRegNet(backbone="resnet18", pretrained="none").num_tasks == 3


def test_single_task_cnn():
    m = SingleTaskCNN(backbone="resnet18", pretrained="none", head_hidden=64)
    out = m(torch.randn(2, 3, 96, 96))
    assert out.shape == (2, 1)
    assert m.num_tasks == 1


def test_unetpp_segmentation():
    m = UNetPlusPlus(in_ch=3, base_ch=16, depth=4)
    out = m(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 1, 64, 64)


def test_unetpp_regressor():
    m = UNetPlusPlusRegressor(base_ch=16, depth=3)
    out = m(torch.randn(2, 3, 64, 64), torch.rand(2, 1, 64, 64))
    assert out.shape == (2, 3)


def test_baseline_factory():
    assert build_baseline_model("vgg16").num_tasks == 1
    assert build_baseline_model("resnet50").num_tasks == 1
    assert build_baseline_model("efficientnet_b4_mtl").num_tasks == 3
    assert build_baseline_model("unet++").num_tasks == 3


def test_random_forest_fit_predict(rng):
    from psoriasis.data.synthetic import make_synthetic_image, sample_pasi_scores

    images = [make_synthetic_image(*sample_pasi_scores(rng), size=64, rng=rng) for _ in range(12)]
    targets = np.stack([sample_pasi_scores(rng) for _ in range(12)])
    rf = RandomForestBaseline(n_estimators=5, n_jobs=1)
    rf.fit(images, targets)
    pred = rf.predict(images)
    assert pred.shape == (12, 3)
    assert pred.min() >= 0.0 and pred.max() <= 4.0
