"""Tests for the synthetic data generator."""

from __future__ import annotations

import numpy as np

from psoriasis import PASI_MAX_SCORE
from psoriasis.data.synthetic import make_synthetic_image, sample_pasi_scores


def test_image_shape_and_range(rng):
    img = make_synthetic_image(2.0, 2.0, 2.0, size=64, rng=rng)
    assert img.shape == (64, 64, 3)
    assert img.dtype == np.uint8
    assert 0 <= img.min() and img.max() <= 255


def test_return_mask(rng):
    img, mask = make_synthetic_image(2.0, 2.0, 2.0, size=64, rng=rng, return_mask=True)
    assert mask.shape == (64, 64)
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    assert mask.max() > 0.0  # some plaque present


def test_scores_in_range(rng):
    for _ in range(200):
        s = sample_pasi_scores(rng)
        assert s.shape == (3,)
        assert np.all(s >= 0.0) and np.all(s <= PASI_MAX_SCORE)
        # 0.5-step discretization
        assert np.allclose(np.round(s / 0.5), s / 0.5)


def test_erythema_increases_redness(rng):
    """Higher E should produce a redder plaque (higher R - (G+B)/2)."""
    _, mask = make_synthetic_image(1.0, 2.0, 2.0, size=96,
                                   rng=np.random.default_rng(1), return_mask=True)
    img_low, _ = make_synthetic_image(1.0, 2.0, 2.0, size=96,
                                      rng=np.random.default_rng(1), return_mask=True)
    img_high, _ = make_synthetic_image(4.0, 2.0, 2.0, size=96,
                                       rng=np.random.default_rng(1), return_mask=True)

    def plaque_redness(img):
        m = mask > 0.5
        r = img[..., 0].astype(float)
        g = img[..., 1].astype(float)
        b = img[..., 2].astype(float)
        return (r - (g + b) / 2.0)[m].mean()

    assert plaque_redness(img_high) > plaque_redness(img_low)


def test_subtypes_generate(rng):
    for st in ("plaque", "guttate", "pustular", "erythrodermic", "inversus"):
        img = make_synthetic_image(2.0, 2.0, 2.0, size=64, rng=rng, subtype=st)
        assert img.shape == (64, 64, 3)
