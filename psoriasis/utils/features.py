"""Handcrafted image features for the traditional Random Forest baseline.

The manuscript's Table 3 describes the RF baseline as using "HSV histograms,
LBP, GLCM".  These descriptors encode the very cues a dermatologist reads from
a psoriasis plaque — redness (erythema), silvery scale texture, and plaque
thickness — and provide a strong contrast against the learned deep features.

All functions are numpy/scikit-image based so the RF baseline has no
dependency on PyTorch at inference time.
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
from skimage import feature as skfeature


def hsv_histogram(rgb: np.ndarray, bins: int = 16, eps: float = 1e-9) -> np.ndarray:
    """Concatenated, L1-normalized HSV channel histograms.

    Parameters
    ----------
    rgb : ndarray, (H, W, 3) uint8
    bins : per-channel histogram bin count

    Returns
    -------
    ndarray, shape (3 * bins,)
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = []
    for ch in range(3):
        h = cv2.calcHist([hsv], [ch], None, [bins], [0, 256]).ravel()
        hist.append(h)
    out = np.concatenate(hist)
    return out / (out.sum() + eps)


def color_moments(rgb: np.ndarray) -> np.ndarray:
    """Mean/std of each RGB + HSV channel (12-dim), capturing global redness."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    feats = []
    for im in (rgb, hsv):
        for ch in range(3):
            plane = im[:, :, ch].astype(np.float32)
            feats.append(plane.mean())
            feats.append(plane.std())
    return np.asarray(feats, dtype=np.float32)


def lbp_histogram(gray: np.ndarray, n_points: int = 8, radius: int = 1) -> np.ndarray:
    """Uniform LBP histogram (texture descriptor for scaling)."""
    lbp = skfeature.local_binary_pattern(gray, n_points, radius, method="uniform")
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist.astype(np.float32)


def glcm_features(gray: np.ndarray, distances: List[int] = (1, 3),
                  angles: List[float] = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)) -> np.ndarray:
    """GLCM-derived statistics (contrast, dissimilarity, homogeneity, energy,
    correlation, ASM).  Captures plaque surface roughness / induration texture.
    """
    glcm = skfeature.graycomatrix(
        gray, distances=distances, angles=angles, levels=256, symmetric=True, normed=True
    )
    contrast = skfeature.graycoprops(glcm, "contrast").ravel()
    dissimilarity = skfeature.graycoprops(glcm, "dissimilarity").ravel()
    homogeneity = skfeature.graycoprops(glcm, "homogeneity").ravel()
    energy = skfeature.graycoprops(glcm, "energy").ravel()
    correlation = skfeature.graycoprops(glcm, "correlation").ravel()
    asm = skfeature.graycoprops(glcm, "ASM").ravel()
    return np.concatenate(
        [contrast, dissimilarity, homogeneity, energy, correlation, asm]
    ).astype(np.float32)


def extract_handcrafted_features(rgb: np.ndarray) -> np.ndarray:
    """Extract the full handcrafted descriptor for one (H, W, 3) uint8 image."""
    if rgb.ndim == 3 and rgb.shape[2] == 3:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = rgb
    # quantize to 256 levels for GLCM to bound the co-occurrence matrix
    gray8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    feats = [
        hsv_histogram(rgb),
        color_moments(rgb),
        lbp_histogram(gray8),
        glcm_features(gray8),
    ]
    return np.concatenate(feats)


def extract_features_batch(images: List[np.ndarray]) -> np.ndarray:
    """Vectorized over a list of uint8 images; returns (N, D) matrix."""
    return np.stack([extract_handcrafted_features(im) for im in images], axis=0)
