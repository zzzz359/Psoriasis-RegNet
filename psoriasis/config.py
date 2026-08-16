"""Configuration system.

Typed dataclasses mirror every knob described in the manuscript's method
section (Sections 3-4).  YAML files under ``configs/`` override defaults; any
key absent from a YAML file keeps its dataclass default, so a config file can
be minimal.

Loading a config::

    from psoriasis.config import load_config
    cfg = load_config("configs/regnet.yaml")
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, get_type_hints

import yaml

from psoriasis import NUM_TASKS, TASK_NAMES


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _coerce_scalar(ftype: Any, value: Any) -> Any:
    """Coerce a string YAML scalar to the dataclass field's primitive type.

    PyYAML leaves e.g. ``1e-3`` as a string; typed fields need real numbers.
    """
    if not isinstance(value, str):
        return value
    try:
        if ftype is float:
            return float(value)
        if ftype is int:
            return int(float(value))
        if ftype is bool:
            return str(value).strip().lower() in ("true", "1", "yes", "on")
    except (ValueError, TypeError):
        return value
    return value


def _from_dict(cls: type, data: Dict[str, Any]) -> Any:
    """Recursively build a dataclass instance from a plain dict."""
    if not is_dataclass(cls):
        return data
    kwargs: Dict[str, Any] = {}
    type_hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    for key, value in (data or {}).items():
        if key not in known:
            raise KeyError(
                f"Unknown config key '{key}' for {cls.__name__}. "
                f"Valid keys: {sorted(known)}"
            )
        ftype = type_hints.get(key)
        if ftype in (float, int, bool):
            kwargs[key] = _coerce_scalar(ftype, value)
        elif is_dataclass(ftype):
            kwargs[key] = _from_dict(ftype, value)
        elif _is_optional_dataclass(ftype) and isinstance(value, dict):
            kwargs[key] = _from_dict(_unwrap_optional(ftype), value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def _unwrap_optional(tp: Any) -> Any:
    args = getattr(tp, "__args__", ())
    for a in args:
        if a is not type(None) and is_dataclass(a):
            return a
    return tp


def _is_optional_dataclass(tp: Any) -> bool:
    args = getattr(tp, "__args__", ())
    return any(is_dataclass(a) for a in args)


def _to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return obj


# --------------------------------------------------------------------------- #
# Sub-configs
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    root: str = "data"                 # dataset root directory
    ann_file: str = "data/annotations.csv"
    image_size: int = 224              # input resolution for Psoriasis-RegNet
    num_workers: int = 4
    # divisor applied to E/S/I targets (1.0 = raw 0-4 scores, matching the
    # manuscript's Smooth-L1 beta=1.0 and MAE reported on the 0-4 scale).
    # The GAN normalizes conditions to [0,1] separately.
    score_scale: float = 1.0
    # label sources present in the annotation file
    label_cols: List[str] = field(
        default_factory=lambda: list(TASK_NAMES)
    )
    # augmentation for the training split
    train_augment: bool = True
    hflip_prob: float = 0.5
    rotate_deg: float = 10.0
    brightness_jitter: float = 0.15
    contrast_jitter: float = 0.15


@dataclass
class OptimConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-2
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    epochs: int = 100
    batch_size: int = 32
    scheduler: str = "cosine"          # 'cosine' | 'step' | 'none'
    grad_clip: float = 0.0             # 0 disables gradient clipping
    val_interval: int = 1              # evaluate validation every N epochs


@dataclass
class RegNetConfig:
    backbone: str = "resnet50"         # torchvision backbone
    pretrained: str = "isic"           # 'isic' | 'imagenet' | path/to.pt
    isic_weights: Optional[str] = None # explicit path to ISIC-2019 checkpoint
    head_hidden: int = 512             # FC-512
    smooth_l1_beta: float = 1.0
    # equal weights confirmed via ablation (Eq. 6)
    loss_weights: Dict[str, float] = field(
        default_factory=lambda: {name: 1.0 for name in TASK_NAMES}
    )
    freeze_backbone: bool = False


@dataclass
class GANConfig:
    resolution: int = 1024             # output resolution (power of two)
    latent_dim: int = 128              # z
    w_dim: int = 512                   # style / w space
    cond_dim: int = 3                  # c = [E, S, I]
    map_z_layers: int = 8              # MLP_z: 8-layer
    map_c_layers: int = 4              # MLP_c: 4-layer
    channel_multiplier: float = 1.0
    # WGAN-GP (Gulrajani et al. 2017): lr 1e-4, Adam(0, 0.9), n_critic=5
    gp_lambda: float = 10.0
    n_critic: int = 5
    # training schedule (StyleGAN-ADA uses kimg)
    total_kimg: int = 25000            # 25 million images (25,000 kimg)
    batch_size: int = 16
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    betas: List[float] = field(default_factory=lambda: [0.0, 0.9])
    fid_interval_kimg: int = 500
    sample_interval_kimg: int = 100


@dataclass
class TrainingConfig:
    seed: int = 42
    device: str = "auto"               # 'auto' | 'cuda' | 'cpu'
    out_dir: str = "runs"
    log_interval: int = 10             # log every N steps
    num_epochs: Optional[int] = None   # alias for OptimConfig.epochs
    mixed_precision: bool = False


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    regnet: RegNetConfig = field(default_factory=RegNetConfig)
    gan: GANConfig = field(default_factory=GANConfig)
    train: TrainingConfig = field(default_factory=TrainingConfig)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_config(path: Optional[str | Path] = None) -> Config:
    """Load a :class:`Config`, optionally overridden by a YAML file."""
    cfg = Config()
    if path is not None:
        path = Path(path)
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        cfg = _from_dict(Config, raw)
    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(_to_dict(cfg), fh, sort_keys=False, allow_unicode=True)


def resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device
