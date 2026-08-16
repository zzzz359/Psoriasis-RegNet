"""Traditional machine-learning baseline — Random Forest on handcrafted features.

Manuscript Table 3: "Random Forest with handcrafted features (HSV histograms,
LBP, GLCM)".  This baseline does not use gradient descent or a GPU; it fits
sklearn regressors on the descriptors in :mod:`psoriasis.utils.features`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from psoriasis import NUM_TASKS, PASI_MAX_SCORE, TASK_NAMES
from psoriasis.utils.features import extract_features_batch


class RandomForestBaseline:
    """Random-forest E/S/I regressor over handcrafted image descriptors."""

    def __init__(self, n_estimators: int = 200, random_state: int = 42,
                 n_jobs: int = -1):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.models = {
            name: RandomForestRegressor(
                n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs
            )
            for name in TASK_NAMES
        }

    def _features(self, images: List[np.ndarray]) -> np.ndarray:
        return extract_features_batch(images)

    def fit(self, images: List[np.ndarray], targets: np.ndarray) -> "RandomForestBaseline":
        """Fit one forest per task.

        Parameters
        ----------
        images  : list of (H, W, 3) uint8 images
        targets : (N, 3) array of E/S/I scores in [0, 4]
        """
        X = self._features(images)
        targets = np.asarray(targets, dtype=np.float32)
        for i, name in enumerate(TASK_NAMES):
            self.models[name].fit(X, targets[:, i])
        return self

    def predict(self, images: List[np.ndarray]) -> np.ndarray:
        """Return (N, 3) predicted scores in [0, 4]."""
        X = self._features(images)
        pred = np.stack(
            [self.models[name].predict(X) for name in TASK_NAMES], axis=1
        )
        return np.clip(pred, 0.0, PASI_MAX_SCORE)
