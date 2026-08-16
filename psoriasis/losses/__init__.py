"""Loss functions."""
from psoriasis.losses.smooth_l1 import (
    SmoothL1Loss,
    smooth_l1_loss,
    multitask_loss,
)
from psoriasis.losses.wgan_gp import (
    critic_loss,
    generator_loss,
    gradient_penalty,
    wgan_gp_losses,
)
from psoriasis.losses.segmentation import bce_dice_loss, dice_coefficient

__all__ = [
    "SmoothL1Loss",
    "smooth_l1_loss",
    "multitask_loss",
    "critic_loss",
    "generator_loss",
    "gradient_penalty",
    "wgan_gp_losses",
    "bce_dice_loss",
    "dice_coefficient",
]
