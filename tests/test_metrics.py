"""Tests for the evaluation metrics."""

from __future__ import annotations

import numpy as np
import torch

from psoriasis.metrics import fid_from_features, mae, pearson_corr, regression_metrics


def test_mae():
    pred = torch.tensor([[1.0, 2.0], [3.0, 0.0]])
    tgt = torch.tensor([[1.0, 2.0], [3.0, 0.0]])
    assert torch.allclose(mae(pred, tgt), torch.zeros(2))


def test_pcc_perfect_correlation():
    pred = torch.tensor([[0.0, 1.0, 2.0, 3.0]]).T
    tgt = pred * 2 + 1  # affine -> PCC == 1
    assert abs(pearson_corr(pred, tgt).item() - 1.0) < 1e-5


def test_pcc_negative_correlation():
    pred = torch.tensor([[0.0, 1.0, 2.0, 3.0]]).T
    tgt = -pred
    assert abs(pearson_corr(pred, tgt).item() + 1.0) < 1e-5


def test_regression_metrics_keys():
    pred = torch.rand(10, 3)
    tgt = torch.rand(10, 3)
    m = regression_metrics(pred, tgt)
    for name in ("E", "S", "I"):
        assert f"mae_{name}" in m and f"pcc_{name}" in m
    assert "avg_mae" in m and "avg_pcc" in m


def test_fid_same_distribution_zero():
    mu = np.array([1.0, 2.0, 3.0])
    sigma = np.eye(3)
    assert abs(fid_from_features(mu, sigma, mu, sigma)) < 1e-4


def test_fid_known_mean_shift():
    # FID = ||mu1 - mu2||^2 + 0 for identity covariances
    mu1 = np.zeros(3)
    mu2 = np.ones(3)
    sigma = np.eye(3)
    assert abs(fid_from_features(mu1, sigma, mu2, sigma) - 3.0) < 1e-4
