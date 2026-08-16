"""Model zoo: Psoriasis-RegNet, baselines, traditional RF, and Psoriasis-GAN."""
from psoriasis.models.regnet import PsoriasisRegNet, RegressionHead, build_regnet
from psoriasis.models.baselines import (
    SingleTaskCNN,
    MultiTaskEfficientNet,
    ViTRegressor,
    UNetPlusPlus,
    UNetPlusPlusRegressor,
    build_baseline_model,
)
from psoriasis.models.traditional import RandomForestBaseline
from psoriasis.models.gan import (
    PsoriasisGAN,
    PsoriasisGenerator,
    PsoriasisDiscriminator,
    build_psoriasis_gan,
)
from psoriasis.models.inception import InceptionV3FeatureExtractor

__all__ = [
    "PsoriasisRegNet",
    "RegressionHead",
    "build_regnet",
    "SingleTaskCNN",
    "MultiTaskEfficientNet",
    "ViTRegressor",
    "UNetPlusPlus",
    "UNetPlusPlusRegressor",
    "build_baseline_model",
    "RandomForestBaseline",
    "PsoriasisGAN",
    "PsoriasisGenerator",
    "PsoriasisDiscriminator",
    "build_psoriasis_gan",
    "InceptionV3FeatureExtractor",
]
