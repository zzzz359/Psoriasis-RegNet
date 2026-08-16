"""Baseline regression models (manuscript Table 3).

* Single-task CNNs: VGG-16, ResNet-50, EfficientNet-B4 (one head per task)
* Single-task transformer: ViT-Base/16
* Multi-task CNN: EfficientNet-B4 with three heads
* Segmentation + regression: U-Net++ -> ResNet-18 regressor

Every model exposes ``forward(image) -> (N, num_tasks)`` so the shared training
loop can drive single-task (num_tasks=1) and multi-task (num_tasks=3) models
uniformly.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from psoriasis import NUM_TASKS, TASK_NAMES
from psoriasis.models.backbone import _try_pretrained, backbone_feature_dim, get_backbone
from psoriasis.models.regnet import RegressionHead


# --------------------------------------------------------------------------- #
# Single-task CNN
# --------------------------------------------------------------------------- #
class SingleTaskCNN(nn.Module):
    """One backbone + one head, predicting a single E/S/I score."""

    def __init__(self, backbone: str = "resnet50", pretrained: str = "imagenet",
                 head_hidden: int = 512):
        super().__init__()
        self.num_tasks = 1
        self.backbone = get_backbone(backbone, pretrained)
        self.head = RegressionHead(backbone_feature_dim(backbone), head_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))  # (N, 1)


# --------------------------------------------------------------------------- #
# Multi-task EfficientNet-B4
# --------------------------------------------------------------------------- #
class MultiTaskEfficientNet(nn.Module):
    """EfficientNet-B4 shared backbone + three regression heads."""

    def __init__(self, pretrained: str = "imagenet", head_hidden: int = 512,
                 num_tasks: int = NUM_TASKS):
        super().__init__()
        if pretrained == "imagenet":
            model = _try_pretrained(
                "efficientnet_b4",
                lambda: tv_models.efficientnet_b4(
                    weights=tv_models.EfficientNet_B4_Weights.IMAGENET1K_V1
                ),
                lambda: tv_models.efficientnet_b4(weights=None),
            )
        else:
            model = tv_models.efficientnet_b4(weights=None)
        self.features = model.features
        self.avgpool = model.avgpool
        self.feature_dim = 1792
        self.num_tasks = num_tasks
        self.heads = nn.ModuleList(
            [RegressionHead(self.feature_dim, head_hidden) for _ in range(num_tasks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.avgpool(self.features(x)).flatten(1)
        return torch.cat([h(feat) for h in self.heads], dim=1)


# --------------------------------------------------------------------------- #
# Vision Transformer
# --------------------------------------------------------------------------- #
class ViTRegressor(nn.Module):
    """ViT-Base/16 backbone + regression head(s)."""

    def __init__(self, pretrained: str = "imagenet", head_hidden: int = 512,
                 num_tasks: int = 1):
        super().__init__()
        if pretrained == "imagenet":
            model = _try_pretrained(
                "vit_b_16",
                lambda: tv_models.vit_b_16(weights=tv_models.ViT_B_16_Weights.IMAGENET1K_V1),
                lambda: tv_models.vit_b_16(weights=None),
            )
        else:
            model = tv_models.vit_b_16(weights=None)
        in_dim = model.heads.head.in_features
        model.heads.head = nn.Identity()
        self.backbone = model
        self.num_tasks = num_tasks
        self.heads = nn.ModuleList(
            [RegressionHead(in_dim, head_hidden) for _ in range(num_tasks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return torch.cat([h(feat) for h in self.heads], dim=1)


# --------------------------------------------------------------------------- #
# U-Net++ (nested skip connections) + ResNet-18 regression
# --------------------------------------------------------------------------- #
class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNetPlusPlus(nn.Module):
    """Compact U-Net++ for lesion segmentation (nested dense skip pathways).

    Node ``X^{i,j}`` receives every same-level node ``X^{i,0..j-1}`` and the
    upsampled node ``X^{i+1,j-1}`` (Zhou et al. 2018).
    """

    def __init__(self, in_ch: int = 3, base_ch: int = 32, depth: int = 4):
        super().__init__()
        self.depth = depth
        ch = [base_ch * (2 ** i) for i in range(depth)]

        # encoder columns X^{i,0}
        self.enc = nn.ModuleList()
        self.pool = nn.ModuleList()
        for d in range(depth):
            in_c = in_ch if d == 0 else ch[d - 1]
            self.enc.append(_ConvBlock(in_c, ch[d]))
            if d < depth - 1:
                self.pool.append(nn.MaxPool2d(2))

        # nested decoder blocks X^{i,j} (j >= 1)
        self.dec = nn.ModuleDict()
        for j in range(1, depth):
            for i in range(depth - j):
                in_c = j * ch[i] + ch[i + 1]  # j same-level nodes + 1 upsampled
                self.dec[f"{i}_{j}"] = _ConvBlock(in_c, ch[i])

        self.out_conv = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # -- encoder: compute X^{i,0} for every level ------------------------
        grid = {}
        cur = self.enc[0](x)
        grid[0] = {0: cur}
        for d in range(1, self.depth):
            cur = self.pool[d - 1](cur)
            cur = self.enc[d](cur)
            grid[d] = {0: cur}

        # -- nested decoding -------------------------------------------------
        for j in range(1, self.depth):
            for i in range(self.depth - j):
                same = [grid[i][k] for k in range(j)]
                up = F.interpolate(grid[i + 1][j - 1], size=grid[i][0].shape[2:],
                                   mode="bilinear", align_corners=False)
                cat = torch.cat(same + [up], dim=1)
                grid[i][j] = self.dec[f"{i}_{j}"](cat)

        return self.out_conv(grid[0][self.depth - 1])


class UNetPlusPlusRegressor(nn.Module):
    """Two-stage pipeline: U-Net++ segmentation -> ResNet-18 E/S/I regression.

    The manuscript's "Segmentation + Regression" baseline regresses E/S/I from
    the segmentation mask rather than raw pixels, isolating the information
    lost by discarding color/texture.
    """

    def __init__(self, base_ch: int = 32, depth: int = 4, pretrained: bool = False,
                 num_tasks: int = NUM_TASKS):
        super().__init__()
        self.segmentor = UNetPlusPlus(in_ch=3, base_ch=base_ch, depth=depth)
        if pretrained:
            resnet = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            resnet = tv_models.resnet18(weights=None)
        # adapt first layer to accept a 1-channel mask
        resnet.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        resnet.fc = nn.Identity()
        self.regressor = resnet
        self.num_tasks = num_tasks
        self.heads = nn.ModuleList([RegressionHead(512, 512) for _ in range(num_tasks)])

    def segment(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.segmentor(x))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = self.segment(x)
        feat = self.regressor(mask)
        return torch.cat([h(feat) for h in self.heads], dim=1)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_baseline_model(name: str) -> nn.Module:
    """Build a baseline model by its paper table name."""
    key = (name.lower().replace(" ", "").replace("-", "")
           .replace("+", "").replace("_", ""))
    if key in ("vgg16", "vgg-16"):
        return SingleTaskCNN("vgg16")
    if key in ("resnet50", "resnet-50"):
        return SingleTaskCNN("resnet50")
    if key in ("efficientnetb4", "efficientnet-b4", "efficientnetb4st"):
        return SingleTaskCNN("efficientnet_b4")
    if key in ("efficientnetb4mtl", "efficientnetb4(mtl)"):
        return MultiTaskEfficientNet()
    if key in ("vitbase", "vit", "vit-base", "vitbase16"):
        return ViTRegressor(num_tasks=1)
    if key in ("unet", "unetreg", "unetpp", "unetplusplus", "unetplusplusregressor"):
        return UNetPlusPlusRegressor()
    raise ValueError(f"Unknown baseline model: {name}")
