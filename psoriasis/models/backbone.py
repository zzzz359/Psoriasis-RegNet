"""Backbone loading (ResNet-50 with ImageNet / ISIC-2019 pre-training).

The manuscript initializes ResNet-50 with ISIC 2019 weights (a public
dermatology archive) rather than ImageNet, because skin-specific priors improve
erythema/scaling/induration regression.  ISIC weights are loaded from an
explicit checkpoint path provided through the configuration.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models


def _try_pretrained(name: str, builder_pretrained, builder_random):
    """Build a pretrained model, using random initialization if the weights
    cannot be downloaded."""
    try:
        return builder_pretrained()
    except Exception as exc:  # noqa: BLE001 — network errors are not uniform
        warnings.warn(
            f"Pretrained weights for '{name}' are unavailable ({exc}); "
            f"using random initialization."
        )
        return builder_random()


def _load_state_dict_from_ckpt(model: nn.Module, ckpt_path: str) -> None:
    """Load a checkpoint that may be a raw state_dict or a training checkpoint."""
    obj = torch.load(ckpt_path, map_location="cpu")
    if isinstance(obj, dict) and "model_state_dict" in obj:
        obj = obj["model_state_dict"]
    if not isinstance(obj, dict):
        raise ValueError(f"Unrecognized checkpoint format in {ckpt_path}")
    # strip 'module.' prefixes (DataParallel) and 'backbone.' prefixes
    cleaned = {}
    for k, v in obj.items():
        k = k.replace("module.", "").replace("backbone.", "")
        cleaned[k] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        warnings.warn(
            f"ISIC checkpoint missing {len(missing)} keys (e.g. the classifier "
            f"head), which is expected when re-purposing a classifier backbone."
        )


def get_backbone(
    name: str = "resnet50",
    pretrained: str = "imagenet",
    isic_weights: Optional[str] = None,
) -> nn.Module:
    """Return a feature-extraction backbone whose ``fc`` is replaced by identity.

    ``pretrained`` is one of ``'imagenet'``, ``'isic'``, or ``'none'``.
    """
    name = name.lower()

    if name == "resnet50":
        if pretrained == "imagenet":
            model = _try_pretrained(
                "resnet50",
                lambda: tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2),
                lambda: tv_models.resnet50(weights=None),
            )
        else:
            model = tv_models.resnet50(weights=None)
    elif name == "resnet18":
        if pretrained == "imagenet":
            model = _try_pretrained(
                "resnet18",
                lambda: tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1),
                lambda: tv_models.resnet18(weights=None),
            )
        else:
            model = tv_models.resnet18(weights=None)
    elif name == "vgg16":
        if pretrained == "imagenet":
            model = _try_pretrained(
                "vgg16",
                lambda: tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1),
                lambda: tv_models.vgg16(weights=None),
            )
        else:
            model = tv_models.vgg16(weights=None)
        # keep the 4096-d FC block, drop only the 1000-way classification layer
        model.classifier = nn.Sequential(*list(model.classifier.children())[:-1])
        return model
    elif name.startswith("efficientnet"):
        from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

        if pretrained == "imagenet":
            model = _try_pretrained(
                "efficientnet_b4",
                lambda: efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1),
                lambda: efficientnet_b4(weights=None),
            )
        else:
            model = efficientnet_b4(weights=None)
        model.classifier = nn.Identity()
        return model
    else:
        raise ValueError(f"Unsupported backbone: {name}")

    # ResNet-family: drop the final FC to expose pooled features
    if pretrained == "isic":
        if isic_weights and Path(isic_weights).exists():
            _load_state_dict_from_ckpt(model, isic_weights)
        else:
            warnings.warn(
                "ISIC-2019 checkpoint path was not provided; loading ImageNet "
                "pre-training. Set 'regnet.isic_weights' to use ISIC."
            )
            model = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)

    model.fc = nn.Identity()
    return model


def backbone_feature_dim(name: str) -> int:
    """Size of the pooled feature vector for a given backbone."""
    dims = {
        "resnet50": 2048,
        "resnet18": 512,
        "vgg16": 4096,
        "efficientnet_b4": 1792,
        "efficientnet-b4": 1792,
    }
    key = name.lower()
    if key in dims:
        return dims[key]
    if key.startswith("efficientnet"):
        return 1792
    if key.startswith("resnet"):
        return 2048
    raise ValueError(f"Unknown backbone feature dim for {name}")
