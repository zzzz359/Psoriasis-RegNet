"""Shared fixtures for the test suite."""

from __future__ import annotations

import numpy as np
import pytest

from psoriasis.data.synthetic import generate_synthetic_dataset


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """A small synthetic dataset (with masks) reused across tests."""
    out = tmp_path_factory.mktemp("synth")
    ann = generate_synthetic_dataset(
        out_dir=out,
        num_train=12,
        num_val=6,
        num_test=6,
        num_external=5,
        size=48,
        seed=0,
        save_masks=True,
    )
    return ann


@pytest.fixture()
def rng():
    return np.random.default_rng(0)
