"""Frechet Inception Distance (FID) — manuscript Eq. 12."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from psoriasis.models.inception import (
    InceptionV3FeatureExtractor,
    inception_transform,
)


def fid_from_features(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """FID from precomputed mean/covariance feature statistics (Eq. 12).

    ``FID = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2 sqrt(sigma1 @ sigma2))``.
    """
    from scipy.linalg import sqrtm

    mu1 = np.asarray(mu1, dtype=np.float64)
    mu2 = np.asarray(mu2, dtype=np.float64)
    sigma1 = np.asarray(sigma1, dtype=np.float64)
    sigma2 = np.asarray(sigma2, dtype=np.float64)

    diff = mu1 - mu2
    mean_term = float(diff @ diff)

    # numerically-stable covariance product sqrt
    offset = np.eye(sigma1.shape[0]) * eps
    covmean = sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    trace_term = float(np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return mean_term + trace_term


def compute_fid_features(
    images: torch.Tensor,
    extractor: Optional[InceptionV3FeatureExtractor] = None,
    batch_size: int = 32,
    device: Optional[str] = None,
) -> np.ndarray:
    """Extract Inception-V3 features (N, 2048) for a tensor of images in [0,1].

    ``images`` should be a float tensor of shape (N, 3, H, W) with values in
    [0, 1] (as produced by ``ToTensor``).  The Inception transform is applied
    internally.
    """
    if extractor is None:
        extractor = InceptionV3FeatureExtractor(pretrained=True)
    device = device or next(extractor.parameters()).device
    extractor.to(device)
    transform = inception_transform()

    feats: List[torch.Tensor] = []
    for i in range(0, images.size(0), batch_size):
        chunk = images[i : i + batch_size].to(device)
        chunk = transform(chunk)
        feats.append(extractor(chunk).cpu())
    return torch.cat(feats, dim=0).numpy()


def compute_fid(
    real_images: torch.Tensor,
    gen_images: torch.Tensor,
    extractor: Optional[InceptionV3FeatureExtractor] = None,
    batch_size: int = 32,
) -> float:
    """Compute FID between two sets of images (each (N, 3, H, W) in [0,1])."""
    real_feat = compute_fid_features(real_images, extractor, batch_size)
    gen_feat = compute_fid_features(gen_images, extractor, batch_size)

    mu1, sigma1 = real_feat.mean(0), np.cov(real_feat, rowvar=False)
    mu2, sigma2 = gen_feat.mean(0), np.cov(gen_feat, rowvar=False)
    return fid_from_features(mu1, sigma1, mu2, sigma2)
