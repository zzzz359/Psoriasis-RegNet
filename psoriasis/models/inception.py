"""Inception-V3 feature extractor for FID (manuscript Eq. 12).

FID compares the means and covariances of 2048-d Inception-V3 features of the
real and generated distributions.  We extract the features at the ``avgpool``
layer (2048-d) via a forward hook, which is robust across torchvision versions.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as T

INCEPTION_SIZE = 299
INCEPTION_DIM = 2048
INCEPTION_MEAN = (0.485, 0.456, 0.406)
INCEPTION_STD = (0.229, 0.224, 0.225)


class InceptionV3FeatureExtractor(nn.Module):
    """Wrap torchvision Inception-V3 to return 2048-d pooled features."""

    def __init__(self, pretrained: bool = True, device: str = "cpu"):
        super().__init__()
        try:
            weights = (
                tv_models.Inception_V3_Weights.DEFAULT if pretrained else None
            )
            self.model = tv_models.inception_v3(
                weights=weights, transform_input=False, aux_logits=False
            )
        except Exception as exc:  # noqa: BLE001 — network failure / no cache
            warnings.warn(
                f"Could not load pretrained Inception-V3 ({exc}); "
                f"using random weights."
            )
            self.model = tv_models.inception_v3(
                weights=None, transform_input=False, aux_logits=False
            )
        self.model.eval()
        self._features: torch.Tensor | None = None
        self.model.avgpool.register_forward_hook(self._hook)
        self.to(device)

    def _hook(self, module, inputs, output) -> None:  # noqa: D401
        self._features = output

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._features = None
        self.model(x)
        return self._features.flatten(1)  # (N, 2048)


def inception_transform() -> T.Compose:
    """Resize/crop/normalize images for Inception-V3 (FID) input."""
    return T.Compose(
        [
            T.Resize(INCEPTION_SIZE),
            T.CenterCrop(INCEPTION_SIZE),
            T.Normalize(mean=INCEPTION_MEAN, std=INCEPTION_STD),
        ]
    )
