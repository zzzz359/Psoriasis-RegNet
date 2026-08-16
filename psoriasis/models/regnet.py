"""Psoriasis-RegNet — multi-task E/S/I regression (manuscript §3.2).

ResNet-50 (ISIC-2019 pre-trained) -> Global Average Pooling -> three
independent shallow heads ``FC-512 -> ReLU -> FC-1``, one per subscore.
This is a classic hard-parameter-sharing multi-task architecture.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from psoriasis import NUM_TASKS
from psoriasis.models.backbone import backbone_feature_dim, get_backbone


class RegressionHead(nn.Module):
    """A single ``FC-hidden -> ReLU -> FC-1`` regression branch."""

    def __init__(self, in_dim: int, hidden: int = 512):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class PsoriasisRegNet(nn.Module):
    """Multi-task regression network for E/S/I severity scores."""

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: str = "isic",
        isic_weights: Optional[str] = None,
        head_hidden: int = 512,
        num_tasks: int = NUM_TASKS,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.backbone = get_backbone(backbone, pretrained, isic_weights)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.feature_dim = backbone_feature_dim(backbone)
        self.num_tasks = num_tasks
        self.heads = nn.ModuleList(
            [RegressionHead(self.feature_dim, head_hidden) for _ in range(num_tasks)]
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)  # (N, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return torch.cat([head(feat) for head in self.heads], dim=1)  # (N, 3)


def build_regnet(cfg) -> PsoriasisRegNet:
    """Construct Psoriasis-RegNet from a :class:`~psoriasis.config.RegNetConfig`."""
    return PsoriasisRegNet(
        backbone=cfg.backbone,
        pretrained=cfg.pretrained,
        isic_weights=cfg.isic_weights,
        head_hidden=cfg.head_hidden,
        freeze_backbone=cfg.freeze_backbone,
    )
