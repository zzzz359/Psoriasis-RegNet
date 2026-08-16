"""Psoriasis-RegNet & Psoriasis-GAN.

A dual-branch deep-learning framework for objective psoriasis severity
assessment (multi-task E/S/I regression) and virtual lesion simulation
(conditional StyleGAN2-ADA generation).

Reference:
    Zheng P., Chen L. "Objective Assessment and Virtual Lesion Simulation of
    Psoriasis Lesion Severity Based on Deep Learning Regression and Generative
    Models" (Manuscript0727).
"""

__version__ = "1.0.0"
__author__ = "Peiyao Zheng, Liuqing Chen"

# Task names (E/S/I) are used throughout as the canonical label order.
TASK_NAMES = ("E", "S", "I")
NUM_TASKS = 3
PASI_MAX_SCORE = 4.0  # each subscore is rated 0-4
