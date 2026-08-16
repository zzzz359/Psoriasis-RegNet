"""Conditional mapping network (manuscript Eq. 3).

``w = MLP_z(z) + MLP_c(c)``

* ``MLP_z``: 8-layer MLP mapping noise ``z in R^128`` to ``w_z in R^512``
* ``MLP_c``: 4-layer MLP mapping condition ``c = [E,S,I] in R^3`` to ``w_c in R^512``
* style fusion via element-wise addition
"""

from __future__ import annotations

import torch
import torch.nn as nn

from psoriasis.models.gan.ops import FullyConnectedLayer


def _mlp(in_dim: int, out_dim: int, num_layers: int, activation: str = "relu") -> nn.Module:
    """Stack ``num_layers`` fully-connected layers (hidden = out_dim)."""
    layers = [FullyConnectedLayer(in_dim, out_dim, activation=activation)]
    for _ in range(num_layers - 2):
        layers.append(FullyConnectedLayer(out_dim, out_dim, activation=activation))
    layers.append(FullyConnectedLayer(out_dim, out_dim, activation="linear"))
    return nn.Sequential(*layers)


class ConditionalMappingNetwork(nn.Module):
    """Maps (z, c) -> fused style vector w."""

    def __init__(self, latent_dim: int = 128, cond_dim: int = 3, w_dim: int = 512,
                 map_z_layers: int = 8, map_c_layers: int = 4):
        super().__init__()
        self.mlp_z = _mlp(latent_dim, w_dim, map_z_layers)
        self.mlp_c = _mlp(cond_dim, w_dim, map_c_layers)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.mlp_z(z) + self.mlp_c(c)  # element-wise fusion (Eq. 3)
